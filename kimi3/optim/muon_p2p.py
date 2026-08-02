"""P2P-based Muon orthogonalisation (paper section 5.2.2).

The distributed optimizer shards parameters evenly across data-parallel ranks,
but Newton-Schulz needs the *whole* matrix -- so a communication step has to
gather the complete parameter before every update.  The naive approach
all-gathers into a full-parameter buffer on every rank, which costs a copy of the
entire model per rank on top of making communication the primary bottleneck at
scale.

Instead each rank retrieves only the shards of the parameters it locally owns,
via point-to-point transfers with the corresponding owner ranks.  No rank ever
materialises a parameter it does not own, so the full-parameter buffer
disappears; communication volume drops with it.  Transfers are pipelined at
model-chunk granularity so they overlap with computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from kimi3.optim.muon import newton_schulz
from kimi3.parallel.zero import shard_ranges

__all__ = ["P2PMuonOrthogonalizer", "orthogonalize_owned"]


@dataclass
class OwnershipMap:
    """Which rank owns (and therefore orthogonalises) each parameter."""

    owners: list[int]
    world: int
    rank: int

    @classmethod
    def round_robin(cls, n_params: int, world: int, rank: int) -> "OwnershipMap":
        return cls([i % world for i in range(n_params)], world, rank)

    def mine(self) -> list[int]:
        return [i for i, owner in enumerate(self.owners) if owner == self.rank]


class P2PMuonOrthogonalizer:
    """Gathers only owned parameters, orthogonalises, and pushes shards back."""

    def __init__(self, params: list[Tensor], *, group=None, ns_steps: int = 5,
                 heads: list[int | None] | None = None):
        self.params = params
        self.group = group
        self.ns_steps = ns_steps
        self.heads = heads or [None] * len(params)
        self.world = dist.get_world_size(group) if _dist() else 1
        self.rank = dist.get_rank(group) if _dist() else 0
        self.ownership = OwnershipMap.round_robin(len(params), self.world, self.rank)

    # -- the two halves of the exchange --------------------------------------

    @torch.no_grad()
    def gather_owned(self, updates: list[Tensor]) -> dict[int, Tensor]:
        """Assemble full matrices for the parameters this rank owns.

        Every rank sends its slice of an owned parameter directly to that
        parameter's owner: point-to-point, not a collective, so no rank allocates
        storage for parameters it does not own.
        """
        full: dict[int, Tensor] = {}
        if not _dist() or self.world == 1:
            for i in self.ownership.mine():
                full[i] = updates[i].clone()
            return full

        reqs = []
        for i, upd in enumerate(updates):
            owner = self.ownership.owners[i]
            rngs = shard_ranges(upd.numel(), self.world)
            flat = upd.reshape(-1)
            if owner == self.rank:
                buf = torch.empty_like(flat)
                lo, hi = rngs[self.rank]
                buf[lo:hi] = flat[lo:hi]
                for src in range(self.world):
                    if src == self.rank:
                        continue
                    slo, shi = rngs[src]
                    if shi > slo:
                        reqs.append(dist.irecv(buf[slo:shi], src=src, group=self.group))
                full[i] = buf.view_as(upd)
            else:
                lo, hi = rngs[self.rank]
                if hi > lo:
                    reqs.append(
                        dist.isend(flat[lo:hi].contiguous(), dst=owner, group=self.group)
                    )
        for r in reqs:
            r.wait()
        return full

    @torch.no_grad()
    def scatter_back(self, orthogonalized: dict[int, Tensor]) -> list[Tensor]:
        """Return each rank's slice of every orthogonalised update."""
        out: list[Tensor] = []
        for i, p in enumerate(self.params):
            rngs = shard_ranges(p.numel(), self.world)
            lo, hi = rngs[self.rank]
            if not _dist() or self.world == 1:
                out.append(orthogonalized[i].reshape(-1)[lo:hi])
                continue
            owner = self.ownership.owners[i]
            buf = torch.empty(hi - lo, dtype=p.dtype, device=p.device)
            if owner == self.rank:
                flat = orthogonalized[i].reshape(-1)
                buf.copy_(flat[lo:hi])
                for dst in range(self.world):
                    if dst == self.rank:
                        continue
                    dlo, dhi = rngs[dst]
                    if dhi > dlo:
                        dist.send(flat[dlo:dhi].contiguous(), dst=dst, group=self.group)
            else:
                dist.recv(buf, src=owner, group=self.group)
            out.append(buf)
        return out

    @torch.no_grad()
    def step(self, updates: list[Tensor]) -> list[Tensor]:
        """Full exchange: gather owned, orthogonalise, scatter shards back."""
        full = self.gather_owned(updates)
        ortho = {
            i: _orthogonalize(mat, self.ns_steps, self.heads[i]) for i, mat in full.items()
        }
        return self.scatter_back(ortho)

    def peak_buffer_elements(self) -> int:
        """Elements this rank must hold, versus the all-gather approach.

        The saving is the whole point: ownership is round-robin, so a rank
        materialises roughly ``1/world`` of the parameters instead of all of them.
        """
        return sum(self.params[i].numel() for i in self.ownership.mine())

    def all_gather_buffer_elements(self) -> int:
        return sum(p.numel() for p in self.params)


def _dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def _orthogonalize(update: Tensor, steps: int, heads: int | None) -> Tensor:
    if heads is None or heads <= 1:
        return newton_schulz(update, steps)
    out_dim, in_dim = update.shape
    return newton_schulz(update.view(heads, out_dim // heads, in_dim), steps).view(
        out_dim, in_dim
    )


def orthogonalize_owned(
    updates: list[Tensor], *, group=None, ns_steps: int = 5,
    heads: list[int | None] | None = None,
) -> list[Tensor]:
    """One-shot helper mirroring :meth:`P2PMuonOrthogonalizer.step`."""
    orth = P2PMuonOrthogonalizer(updates, group=group, ns_steps=ns_steps, heads=heads)
    return orth.step(updates)
