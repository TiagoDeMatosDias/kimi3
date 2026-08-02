"""Unified activation manager (paper section 5.2.2).

Every tensor saved for the backward pass is associated with a *storage backend*.
Recomputation, quantisation, and offload/remote-offload are then just policies
under one abstraction, freely composable at tensor granularity and declared with
lightweight annotations -- fully decoupled from model code, which is what makes
them tunable without touching the architecture.

In K3 most activations use block-wise FP8 combined with offload, and elementwise
operators are configured with recomputation.  All GPU memory is allocated on the
main compute stream and managed within a single pool, avoiding multi-stream
fragmentation and host-bound synchronisation; activations are prefetched back at
layer granularity and overlapped with computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import torch
from torch import Tensor

from kimi3.quant.fp8_blockwise import BlockFP8, quantize_blockwise

__all__ = ["Policy", "ActivationManager", "SavedTensor"]


class Policy(str, Enum):
    KEEP = "keep"                 # resident, original precision
    FP8 = "fp8"                   # resident, block-wise FP8
    OFFLOAD = "offload"           # moved to CPU, fetched back on demand
    REMOTE_OFFLOAD = "remote"     # moved to a peer pipeline rank's memory
    RECOMPUTE = "recompute"       # not stored at all; recomputed in backward


@dataclass
class SavedTensor:
    name: str
    policy: Policy
    payload: Tensor | BlockFP8 | None = None
    recompute_fn: object = None
    shape: tuple[int, ...] = ()
    dtype: torch.dtype = torch.float32
    device: torch.device | None = None

    def bytes_on_gpu(self) -> int:
        if self.policy in (Policy.OFFLOAD, Policy.REMOTE_OFFLOAD, Policy.RECOMPUTE):
            return 0
        if isinstance(self.payload, BlockFP8):
            return self.payload.nbytes()
        if isinstance(self.payload, Tensor):
            return self.payload.numel() * self.payload.element_size()
        return 0

    def restore(self) -> Tensor:
        if self.policy == Policy.RECOMPUTE:
            assert callable(self.recompute_fn), f"{self.name} has no recompute function"
            return self.recompute_fn()
        if isinstance(self.payload, BlockFP8):
            return self.payload.dequantize()
        assert isinstance(self.payload, Tensor)
        if self.policy in (Policy.OFFLOAD, Policy.REMOTE_OFFLOAD):
            return self.payload.to(self.device or self.payload.device, non_blocking=True)
        return self.payload


@dataclass
class ActivationManager:
    """A single pool with per-tensor policies.

    ``peer_store`` stands in for the remote pipeline rank's memory; in a real run
    it is backed by a transfer engine, but the accounting -- which bytes leave
    this device -- is identical.
    """

    default_policy: Policy = Policy.KEEP
    fp8_block_size: int = 128
    saved: dict[str, SavedTensor] = field(default_factory=dict)
    peer_store: dict[str, Tensor] = field(default_factory=dict)
    policies: dict[str, Policy] = field(default_factory=dict)

    def annotate(self, name: str, policy: Policy) -> None:
        """Declare a policy for a tensor by name -- the "lightweight annotation"
        that keeps storage decisions out of the model code."""
        self.policies[name] = policy

    def save(self, name: str, tensor: Tensor, *, recompute_fn=None) -> SavedTensor:
        policy = self.policies.get(name, self.default_policy)
        entry = SavedTensor(
            name=name,
            policy=policy,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device=tensor.device,
            recompute_fn=recompute_fn,
        )
        if policy == Policy.RECOMPUTE:
            if recompute_fn is None:
                raise ValueError(f"tensor '{name}' is marked recompute but has no function")
        elif policy == Policy.FP8:
            entry.payload = quantize_blockwise(tensor, self.fp8_block_size)
        elif policy == Policy.OFFLOAD:
            entry.payload = tensor.detach().to("cpu", non_blocking=True)
        elif policy == Policy.REMOTE_OFFLOAD:
            self.peer_store[name] = tensor.detach().to("cpu", non_blocking=True)
            entry.payload = self.peer_store[name]
        else:
            entry.payload = tensor.detach()
        self.saved[name] = entry
        return entry

    def restore(self, name: str) -> Tensor:
        return self.saved[name].restore()

    def release(self, name: str) -> None:
        self.saved.pop(name, None)
        self.peer_store.pop(name, None)

    def clear(self) -> None:
        self.saved.clear()
        self.peer_store.clear()

    # -- accounting ----------------------------------------------------------

    def gpu_bytes(self) -> int:
        return sum(e.bytes_on_gpu() for e in self.saved.values())

    def resident_bytes_if_kept(self) -> int:
        out = 0
        for e in self.saved.values():
            n = 1
            for d in e.shape:
                n *= d
            out += n * torch.finfo(e.dtype).bits // 8 if e.dtype.is_floating_point else n
        return out

    def report(self) -> dict[str, float]:
        kept = self.resident_bytes_if_kept()
        actual = self.gpu_bytes()
        return {
            "tensors": float(len(self.saved)),
            "gpu_bytes": float(actual),
            "if_all_kept": float(kept),
            "reduction": float(kept / actual) if actual else float("inf"),
        }


def moe_permuted_prob_grad(act_output: Tensor, doutput: Tensor, weights: Tensor) -> Tensor:
    """Gradient of the routing weights, rewritten to avoid saving ``output``.

    In the native MoE implementation the gradient of the permuted probabilities
    depends on the layer's ``output``, which therefore has to be kept alive
    through the backward pass.  Following SonicMoE, the same quantity is
    expressed in terms of the intermediate ``act_output`` and the upstream
    ``doutput`` instead, at the cost of one extra lightweight elementwise
    computation -- removing a large tensor from the activation set.
    """
    return (act_output * doutput).sum(dim=-1, keepdim=True) * torch.ones_like(weights)
