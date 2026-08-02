"""Pipeline parallelism with virtual stages (paper section 5.2).

Two things are specific to K3 here.

**Cache-based AttnRes communication.**  Block Attention Residuals give every
layer access to all preceding block representations, which under pipeline
parallelism would mean shipping the whole set across every stage boundary.
Instead only *newly generated* block representations are transferred
incrementally between stages, and they are released as soon as the micro-batch
finishes -- reaching the theoretical lower bound on the memory the residual
structure costs.  The block representation itself is generated once at the
boundary layer and shared by every subsequent layer, resident on the GPU.

**Balanced activations across ranks.**  Under interleaved 1F1B, activations are
distributed unevenly: early pipeline ranks accumulate more resident micro-batches
during warmup than late ones.  Rather than sizing every rank for the worst case,
excess activations are remotely offloaded to the memory of *other* pipeline
ranks, evening out the footprint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor

__all__ = [
    "PipelineSchedule",
    "partition_layers",
    "AttnResCache",
    "one_f_one_b_schedule",
    "activation_balance",
]


def partition_layers(n_layers: int, pp: int, virtual_stages: int = 1) -> list[list[int]]:
    """Split layers into ``pp * virtual_stages`` chunks, as evenly as possible.

    Exact divisibility is not required: 93 layers over 16 stages simply gives
    some stages one more layer than others.
    """
    n_chunks = pp * virtual_stages
    if n_chunks > n_layers:
        raise ValueError(f"cannot split {n_layers} layers into {n_chunks} chunks")
    base, extra = divmod(n_layers, n_chunks)
    chunks, start = [], 0
    for i in range(n_chunks):
        size = base + (1 if i < extra else 0)
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


@dataclass
class PipelineSchedule:
    """The order of forward and backward micro-batch steps on one rank."""

    stage: int
    n_stages: int
    n_micro_batches: int
    virtual_stages: int = 1
    steps: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def warmup_steps(self) -> int:
        """Forward-only micro-batches before the steady state begins."""
        return min(
            self.n_micro_batches,
            (self.n_stages - self.stage - 1) * self.virtual_stages + self.virtual_stages - 1,
        )


def one_f_one_b_schedule(
    stage: int, n_stages: int, n_micro_batches: int, virtual_stages: int = 1
) -> PipelineSchedule:
    """Interleaved 1F1B: warm up, alternate forward/backward, drain."""
    sched = PipelineSchedule(stage, n_stages, n_micro_batches, virtual_stages)
    warmup = min(n_micro_batches, (n_stages - stage - 1) + 1)
    steps: list[tuple[str, int, int]] = []
    for m in range(warmup):
        steps.append(("forward", m, 0))
    fwd, bwd = warmup, 0
    while bwd < n_micro_batches:
        if fwd < n_micro_batches:
            steps.append(("forward", fwd, 0))
            fwd += 1
        steps.append(("backward", bwd, 0))
        bwd += 1
    sched.steps = steps
    return sched


@dataclass
class AttnResCache:
    """Incremental transfer of block representations across stage boundaries.

    Each stage receives the blocks completed upstream, appends the ones it
    generates, and forwards only the new ones.  Entries are dropped when their
    micro-batch retires, so the resident set never exceeds the number of blocks
    alive for in-flight micro-batches.
    """

    blocks: dict[int, list[Tensor]] = field(default_factory=dict)
    transferred: int = 0
    bytes_transferred: int = 0

    def receive(self, micro_batch: int, incoming: list[Tensor]) -> None:
        self.blocks[micro_batch] = list(incoming)

    def append(self, micro_batch: int, block: Tensor) -> None:
        self.blocks.setdefault(micro_batch, []).append(block)

    def outgoing(self, micro_batch: int, n_already_sent: int) -> list[Tensor]:
        """Only the blocks created on this stage travel onward."""
        new = self.blocks.get(micro_batch, [])[n_already_sent:]
        self.transferred += len(new)
        self.bytes_transferred += sum(t.numel() * t.element_size() for t in new)
        return new

    def retire(self, micro_batch: int) -> None:
        self.blocks.pop(micro_batch, None)

    def resident_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for blocks in self.blocks.values()
            for t in blocks
        )

    def naive_bytes(self, n_stages: int) -> int:
        """What re-sending the full set at every boundary would cost."""
        return self.resident_bytes() * n_stages


def activation_balance(
    per_stage_micro_batches: list[int], capacity: int
) -> list[tuple[int, int, int]]:
    """Plan remote activation offloads to level the 1F1B memory skew.

    Returns ``(from_stage, to_stage, count)`` moves that bring every stage within
    ``capacity``.  Early stages hold more resident micro-batches during warmup;
    late stages have headroom, so the excess is parked in their memory.
    """
    loads = list(per_stage_micro_batches)
    moves: list[tuple[int, int, int]] = []
    for src in range(len(loads)):
        while loads[src] > capacity:
            dst = min(range(len(loads)), key=lambda i: loads[i])
            if loads[dst] >= capacity:
                break
            move = min(loads[src] - capacity, capacity - loads[dst])
            loads[src] -= move
            loads[dst] += move
            moves.append((src, dst, move))
    return moves
