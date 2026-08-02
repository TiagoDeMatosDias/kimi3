"""Resumable sandbox lifecycle (paper section 5.3.2).

As agents get more capable they explore more aggressively and may attempt reward
hacking, which stresses container-based runtimes -- the paper reports kernel
panics and deadlocks from unintended agent operations.  At the same time complex
tasks need a sandbox close to a real environment: mounting disks, running
containers, even launching virtual machines.  AgentENV therefore runs isolated
microVMs (Firecracker) rather than containers.

Three lifecycle operations make long-horizon RL affordable:

* **Pause and resume.**  A paused sandbox consumes no memory or CPU, and a
  sandbox can be paused whenever the agent is waiting on model inference -- which
  accounts for as much as 98% of the sandbox's lifetime.  This is what makes
  partial rollout's paused trajectories nearly free.
* **Fork.**  Creates a new sandbox from the exact state of the original while
  keeping it running -- useful for reward judging without side effects.
* **Snapshot.**  Taken at regular intervals for error recovery.

Incremental checkpointing saves only the pages dirtied since the last checkpoint,
achieving the paper's 133 ms checkpoint and 49 ms resume latencies.

Implemented here: the lifecycle contract with a local in-process backend, plus
the state accounting the RL scheduler depends on.  A Firecracker backend plugs in
behind the same interface.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

__all__ = ["SandboxState", "Sandbox", "LocalSandbox", "SandboxPool", "Checkpoint"]


class SandboxState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    DESTROYED = "destroyed"


@dataclass
class Checkpoint:
    """An incremental checkpoint: only pages dirtied since the previous one."""

    ident: int
    dirty_pages: dict[str, Any]
    parent: int | None = None

    def size(self) -> int:
        return len(self.dirty_pages)


class Sandbox(Protocol):
    state: SandboxState

    def start(self) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def fork(self) -> "Sandbox": ...
    def snapshot(self) -> Checkpoint: ...
    def destroy(self) -> None: ...


@dataclass
class LocalSandbox:
    """In-process backend with the same lifecycle contract as the microVM one."""

    ident: int
    state: SandboxState = SandboxState.CREATED
    memory: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[Checkpoint] = field(default_factory=list)
    _clean: dict[str, Any] = field(default_factory=dict)
    _next_ckpt: int = 0
    #: Wall-clock accounting the scheduler uses.
    paused_ticks: int = 0
    running_ticks: int = 0

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        if self.state is SandboxState.DESTROYED:
            raise RuntimeError("cannot start a destroyed sandbox")
        self.state = SandboxState.RUNNING

    def pause(self) -> None:
        """A paused sandbox consumes no CPU or memory budget."""
        if self.state is not SandboxState.RUNNING:
            raise RuntimeError(f"cannot pause from state {self.state}")
        self.state = SandboxState.PAUSED

    def resume(self) -> None:
        if self.state is not SandboxState.PAUSED:
            raise RuntimeError(f"cannot resume from state {self.state}")
        self.state = SandboxState.RUNNING

    def fork(self) -> "LocalSandbox":
        """Branch from the exact current state; the original keeps running."""
        if self.state is SandboxState.DESTROYED:
            raise RuntimeError("cannot fork a destroyed sandbox")
        child = LocalSandbox(
            ident=self.ident * 1000 + len(self.checkpoints) + 1,
            state=self.state,
            memory=copy.deepcopy(self.memory),
        )
        child._clean = copy.deepcopy(self.memory)
        return child

    def snapshot(self) -> Checkpoint:
        """Incremental: only what changed since the previous checkpoint."""
        dirty = {k: v for k, v in self.memory.items() if self._clean.get(k) != v}
        ckpt = Checkpoint(
            ident=self._next_ckpt,
            dirty_pages=copy.deepcopy(dirty),
            parent=self.checkpoints[-1].ident if self.checkpoints else None,
        )
        self._next_ckpt += 1
        self.checkpoints.append(ckpt)
        self._clean = copy.deepcopy(self.memory)
        return ckpt

    def restore(self, upto: int | None = None) -> dict[str, Any]:
        """Replay the checkpoint chain to reconstruct full state."""
        out: dict[str, Any] = {}
        for ckpt in self.checkpoints:
            out.update(ckpt.dirty_pages)
            if upto is not None and ckpt.ident == upto:
                break
        return out

    def destroy(self) -> None:
        self.state = SandboxState.DESTROYED
        self.memory.clear()

    # -- accounting ----------------------------------------------------------

    def tick(self, n: int = 1) -> None:
        if self.state is SandboxState.PAUSED:
            self.paused_ticks += n
        elif self.state is SandboxState.RUNNING:
            self.running_ticks += n

    @property
    def paused_fraction(self) -> float:
        total = self.paused_ticks + self.running_ticks
        return self.paused_ticks / total if total else 0.0


@dataclass
class SandboxPool:
    """Manages many sandboxes; only running ones consume the budget.

    K3's training and evaluation created 51,219,741 sandboxes across 1,505,678
    images, with memory overcommit up to 6.5x -- feasible precisely because
    paused sandboxes cost nothing.
    """

    capacity: int = 64
    sandboxes: dict[int, LocalSandbox] = field(default_factory=dict)
    _next_id: int = 0

    def create(self) -> LocalSandbox:
        if self.running_count() >= self.capacity:
            raise RuntimeError("sandbox pool is at capacity; pause something first")
        sb = LocalSandbox(ident=self._next_id)
        self._next_id += 1
        self.sandboxes[sb.ident] = sb
        sb.start()
        return sb

    def running_count(self) -> int:
        return sum(
            1 for s in self.sandboxes.values() if s.state is SandboxState.RUNNING
        )

    def paused_count(self) -> int:
        return sum(1 for s in self.sandboxes.values() if s.state is SandboxState.PAUSED)

    def overcommit_ratio(self) -> float:
        """Total sandboxes divided by those actually consuming resources."""
        running = self.running_count()
        alive = sum(
            1 for s in self.sandboxes.values() if s.state is not SandboxState.DESTROYED
        )
        return alive / running if running else float("inf")
