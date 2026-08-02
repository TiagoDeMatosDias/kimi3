"""Process-group construction for the PP x EP x CP x DP mesh (paper section 5.2).

K3 pre-training combines pipeline parallelism with virtual stages, expert
parallelism, ZeRO-1 data parallelism, Pipeline ZeRO-2 gradient sharding, and
context parallelism.  This module owns the mesh so the rest of the code can ask
for "my expert-parallel group" without recomputing rank arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.distributed as dist

__all__ = ["ParallelGroups", "init_groups", "is_distributed"]


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


@dataclass
class ParallelGroups:
    world_size: int
    rank: int
    pp: int = 1
    ep: int = 1
    cp: int = 1
    dp: int = 1
    pp_group: object = None
    ep_group: object = None
    cp_group: object = None
    dp_group: object = None

    # -- coordinates ---------------------------------------------------------

    @property
    def pp_rank(self) -> int:
        return (self.rank // (self.ep * self.cp)) % self.pp

    @property
    def ep_rank(self) -> int:
        return self.rank % self.ep

    @property
    def cp_rank(self) -> int:
        return (self.rank // self.ep) % self.cp

    @property
    def dp_rank(self) -> int:
        return self.rank // (self.ep * self.cp * self.pp)

    def group_for(self, kind: str):
        return {
            "pp": self.pp_group,
            "ep": self.ep_group,
            "cp": self.cp_group,
            "dp": self.dp_group,
        }[kind]

    def describe(self) -> str:
        return (
            f"rank {self.rank}/{self.world_size}: "
            f"pp={self.pp_rank}/{self.pp} ep={self.ep_rank}/{self.ep} "
            f"cp={self.cp_rank}/{self.cp} dp={self.dp_rank}/{self.dp}"
        )


def init_groups(pp: int = 1, ep: int = 1, cp: int = 1) -> ParallelGroups:
    """Build the mesh from the current process group.

    Rank layout is ``ep`` fastest, then ``cp``, then ``pp``, then ``dp`` -- expert
    dispatch is the most communication-intensive collective, so its ranks are
    kept adjacent.
    """
    if not is_distributed():
        return ParallelGroups(world_size=1, rank=0, pp=1, ep=1, cp=1, dp=1)

    world = dist.get_world_size()
    rank = dist.get_rank()
    if world % (pp * ep * cp) != 0:
        raise ValueError(f"world size {world} is not divisible by pp*ep*cp={pp * ep * cp}")
    dp = world // (pp * ep * cp)

    groups = ParallelGroups(world_size=world, rank=rank, pp=pp, ep=ep, cp=cp, dp=dp)

    def build(stride: int, size: int):
        """Create all groups whose members differ only along one axis."""
        mine = None
        for start in range(world):
            if start % (stride * size) >= stride:
                continue
            ranks = [start + i * stride for i in range(size)]
            if any(r >= world for r in ranks):
                continue
            group = dist.new_group(ranks)
            if rank in ranks:
                mine = group
        return mine

    groups.ep_group = build(1, ep) if ep > 1 else None
    groups.cp_group = build(ep, cp) if cp > 1 else None
    groups.pp_group = build(ep * cp, pp) if pp > 1 else None
    groups.dp_group = build(ep * cp * pp, dp) if dp > 1 else None
    return groups
