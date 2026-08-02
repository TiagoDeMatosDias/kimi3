"""ZeRO-1 data parallelism and Pipeline ZeRO-2 gradient sharding (section 5.2.2).

Beyond activations, the other large consumers at 2.8T are optimizer state and
gradients.  K3 shards optimizer state across data-parallel ranks (ZeRO-1) and
gradients on top of that (Pipeline ZeRO-2), with a twist: the gradient *shards*
live in CPU memory.  The double gradient buffer stays resident on the GPU so the
backward pass is unaffected; once gradients are reduced across data-parallel
ranks, they are accumulated into the CPU shards.  Peak GPU usage drops by the
size of the full gradient set without changing the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import Tensor

__all__ = ["ShardedGradients", "ZeroConfig", "shard_ranges", "reduce_scatter_grads"]


@dataclass
class ZeroConfig:
    stage: int = 1
    offload_to_cpu: bool = False
    group: object = None

    @property
    def shards_gradients(self) -> bool:
        return self.stage >= 2


def shard_ranges(numel: int, world: int) -> list[tuple[int, int]]:
    """Contiguous, near-equal ranges covering ``numel``.

    Contiguity matters: a rank's shard is one slice, so reduce-scatter and the
    optimizer step both operate on views rather than gathers.
    """
    per = -(-numel // world)
    return [(min(i * per, numel), min((i + 1) * per, numel)) for i in range(world)]


@dataclass
class ShardedGradients:
    """Owns the CPU-resident gradient shards for one parameter group."""

    params: list[Tensor]
    world: int
    rank: int
    offload_to_cpu: bool = True
    group: object = None
    shards: list[Tensor] = field(default_factory=list)
    ranges: list[list[tuple[int, int]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        device = torch.device("cpu") if self.offload_to_cpu else self.params[0].device
        for p in self.params:
            rngs = shard_ranges(p.numel(), self.world)
            lo, hi = rngs[self.rank]
            self.ranges.append(rngs)
            self.shards.append(torch.zeros(hi - lo, dtype=torch.float32, device=device))

    def zero_(self) -> None:
        for s in self.shards:
            s.zero_()

    @torch.no_grad()
    def accumulate(self) -> None:
        """Reduce gradients across data-parallel ranks, then fold this rank's
        slice into its CPU shard and release the GPU gradient.

        The reduction is a reduce-scatter rather than an all-reduce: each rank
        only ever needs its own slice, so paying for the full result would double
        the communication volume for nothing.  ``reduce_scatter_grads`` chunks
        exactly as ``shard_ranges`` does, so the returned shard aligns with this
        rank's range and only its tail padding is dropped.
        """
        distributed = dist.is_available() and dist.is_initialized() and self.world > 1
        scattered = reduce_scatter_grads(self.params, group=self.group) if distributed else None

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            lo, hi = self.ranges[i][self.rank]
            if scattered is not None:
                piece = scattered[i][: hi - lo].float()
            else:
                piece = p.grad.reshape(-1).float()[lo:hi]
            self.shards[i].add_(piece.to(self.shards[i].device))
            p.grad = None                       # the GPU copy is no longer needed

    @torch.no_grad()
    def materialise(self, index: int) -> Tensor:
        """Rebuild the full gradient for one parameter (all-gather of shards)."""
        p = self.params[index]
        if not (dist.is_available() and dist.is_initialized() and self.world > 1):
            return self.shards[index].to(p.device).reshape(p.shape)
        pieces = [torch.empty_like(self.shards[index]) for _ in range(self.world)]
        dist.all_gather(pieces, self.shards[index].contiguous(), group=self.group)
        flat = torch.cat(pieces)[: p.numel()]
        return flat.to(p.device).reshape(p.shape)

    def gpu_bytes_saved(self) -> int:
        """Gradient bytes kept off the GPU by this sharding."""
        if not self.offload_to_cpu:
            total = sum(p.numel() for p in self.params) * 4
            return total - total // self.world
        return sum(p.numel() for p in self.params) * 4


@torch.no_grad()
def reduce_scatter_grads(params: list[Tensor], group=None) -> list[Tensor]:
    """Reduce-scatter gradients: each rank ends up with its own slice only.

    Half the communication volume of an all-reduce, which is what ZeRO buys on
    top of the memory saving.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return [p.grad.reshape(-1) if p.grad is not None else torch.zeros(0) for p in params]
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    out = []
    for p in params:
        grad = (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
        pad = (-grad.numel()) % world
        if pad:
            grad = torch.cat([grad, grad.new_zeros(pad)])
        chunks = list(grad.chunk(world))
        shard = torch.empty_like(chunks[rank])
        dist.reduce_scatter(shard, [c.contiguous() for c in chunks], group=group)
        out.append(shard / world)
    return out
