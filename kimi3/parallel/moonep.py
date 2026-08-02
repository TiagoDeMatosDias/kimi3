r"""MoonEP: perfectly balanced expert-parallel MoE execution (section 5.2.1, appendix E).

Conventional expert parallelism leaves token loads uneven across ranks.  The cost
is not only the idle time of the light ranks: the routed-expert activations then
have shapes that vary per step and per layer, which fragments memory, and the
host must synchronise with the device before every layer just to learn the
computation shape, stalling the pipeline.

MoonEP removes all three problems by making the load *exactly* equal.  Every rank
receives precisely ``S * K`` tokens, where ``S`` is the sequence length and ``K``
the number of experts per token.  Balance is achieved by replicating some experts
onto ranks that are not their home -- *dynamic redundant experts*, planned afresh
each micro-batch from the router's output.

The question is how many redundant copies are needed.  Appendix E answers it:
``M(I) <= E/R`` always, and the bound is essentially tight.  The construction is
what this module implements:

    Repeatedly pick an underloaded rank ``u`` and an overloaded rank ``o``, and
    move exactly ``target - load(u)`` tokens from ``o`` to ``u``.

``o`` always has enough to give (``load(o) > target >= deficit(u)``), so ``u``
lands exactly on target and is never touched again.  Each iteration balances one
rank permanently, so the process terminates after at most ``R - 1`` moves; and
because every rank is filled at most once, all of its remote tokens come from a
*single* other rank -- which homes only ``E/R`` experts.  Hence at most ``E/R``
redundant copies per rank.

Reserving ``E/R`` redundant slots per rank therefore guarantees a feasible plan
always exists, so training is never interrupted.  Schemes that preset the number
of redundant experts or impose a per-rank token cap have to stop when no feasible
plan fits the cap, and the cap itself needs manual tuning while still leaving
residual imbalance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import Tensor

__all__ = [
    "RedundancyPlan",
    "plan_redundant_experts",
    "MoonEP",
    "redundancy_lower_bound",
]


@dataclass
class RedundancyPlan:
    n_experts: int
    n_ranks: int
    experts_per_rank: int
    #: ``holdings[rank][expert] = number of tokens this rank computes for it``.
    holdings: list[dict[int, int]] = field(default_factory=list)
    #: Experts a rank computes that are not homed on it.
    redundant: list[set[int]] = field(default_factory=list)
    #: Number of fill operations the planner performed.
    moves: int = 0

    def home_rank(self, expert: int) -> int:
        return expert // self.experts_per_rank

    def tokens_per_rank(self) -> list[int]:
        return [sum(h.values()) for h in self.holdings]

    def max_redundant(self) -> int:
        return max((len(r) for r in self.redundant), default=0)

    @property
    def capacity(self) -> int:
        """The appendix E bound: ``E / R`` redundant slots per rank."""
        return -(-self.n_experts // self.n_ranks)

    def is_balanced(self) -> bool:
        counts = self.tokens_per_rank()
        return len(set(counts)) <= 1

    def respects_bound(self) -> bool:
        return self.max_redundant() <= self.capacity

    def summary(self) -> dict[str, float]:
        return {
            "balanced": float(self.is_balanced()),
            "max_redundant": float(self.max_redundant()),
            "capacity": float(self.capacity),
            "moves": float(self.moves),
        }


def plan_redundant_experts(
    loads: list[int] | Tensor,
    n_ranks: int,
    *,
    experts_per_rank: int | None = None,
) -> RedundancyPlan:
    """Plan a perfectly balanced assignment (appendix E's construction).

    ``loads[e]`` is the number of token-expert assignments routed to expert ``e``.
    The total must divide evenly by ``n_ranks``; with Top-``K`` routing over ``S``
    tokens per rank the total is ``S * K * R``, so the target is exactly ``S * K``.
    """
    if isinstance(loads, Tensor):
        loads = [int(x) for x in loads.tolist()]
    n_experts = len(loads)
    experts_per_rank = experts_per_rank or -(-n_experts // n_ranks)

    total = sum(loads)
    if total % n_ranks != 0:
        raise ValueError(
            f"total token-expert assignments {total} is not divisible by {n_ranks} ranks; "
            "MoonEP's static shapes require an exactly divisible total"
        )
    target = total // n_ranks

    plan = RedundancyPlan(n_experts, n_ranks, experts_per_rank)
    plan.holdings = [{} for _ in range(n_ranks)]
    plan.redundant = [set() for _ in range(n_ranks)]

    # Start with every rank holding exactly its home experts' tokens.
    for e, load in enumerate(loads):
        if load:
            home = min(e // experts_per_rank, n_ranks - 1)
            plan.holdings[home][e] = plan.holdings[home].get(e, 0) + load

    current = [sum(h.values()) for h in plan.holdings]

    while True:
        under = next((r for r in range(n_ranks) if current[r] < target), None)
        if under is None:
            break
        over = max(range(n_ranks), key=lambda r: current[r])
        if current[over] <= target:
            break  # already balanced within integer rounding
        need = target - current[under]

        # Move `need` tokens from `over`.  Largest experts first keeps the number
        # of distinct experts moved -- and therefore redundant copies -- small.
        for expert in sorted(plan.holdings[over], key=lambda e: -plan.holdings[over][e]):
            if need == 0:
                break
            take = min(plan.holdings[over][expert], need)
            plan.holdings[over][expert] -= take
            if plan.holdings[over][expert] == 0:
                del plan.holdings[over][expert]
            plan.holdings[under][expert] = plan.holdings[under].get(expert, 0) + take
            if expert // experts_per_rank != under:
                plan.redundant[under].add(expert)
            need -= take

        current = [sum(h.values()) for h in plan.holdings]
        plan.moves += 1
        if plan.moves > n_ranks * n_ranks:  # pragma: no cover - safety valve
            raise RuntimeError("MoonEP planner failed to converge")

    return plan


def redundancy_lower_bound(loads: list[int], n_ranks: int, experts_per_rank: int) -> int:
    """A lower bound on the redundant copies any plan must use.

    Every rank whose home experts carry fewer than the target load must compute
    at least one expert homed elsewhere, so the maximum over ranks is at least 1
    whenever the routing is imbalanced at all.  The paper computes exact optima
    offline with an integer linear program as references for the online planner;
    this bound is the cheap check that the planner is not doing something absurd.
    """
    target = sum(loads) // n_ranks
    home = [0] * n_ranks
    for e, load in enumerate(loads):
        home[min(e // experts_per_rank, n_ranks - 1)] += load
    return 1 if any(h < target for h in home) else 0


class MoonEP:
    """Dispatch and combine for expert-parallel MoE with static shapes.

    The permutation the planner produces is applied once, writing each token
    directly into its expert-grouped destination slot -- the fused
    permute/unpermute of section 5.2.1.  Because every rank receives exactly
    ``S * K`` tokens, the communication buffer is a fixed ``S * K`` rather than
    the worst-case ``S * K * R`` a variable-load scheme must reserve, and the
    grouped-GEMM shapes are known before launch, so no per-layer host
    synchronisation is needed.
    """

    def __init__(self, n_experts: int, n_ranks: int, *, group=None):
        self.n_experts = n_experts
        self.n_ranks = n_ranks
        self.experts_per_rank = -(-n_experts // n_ranks)
        self.group = group
        self.last_plan: RedundancyPlan | None = None

    # -- planning ------------------------------------------------------------

    def plan(self, expert_ids: Tensor) -> RedundancyPlan:
        """Plan from a flat tensor of routed expert ids (one entry per assignment)."""
        loads = torch.bincount(expert_ids.reshape(-1), minlength=self.n_experts)
        if dist.is_available() and dist.is_initialized() and self.group is not None:
            dist.all_reduce(loads, group=self.group)
        plan = plan_redundant_experts(
            loads, self.n_ranks, experts_per_rank=self.experts_per_rank
        )
        self.last_plan = plan
        return plan

    # -- dispatch ------------------------------------------------------------

    def build_permutation(
        self, expert_ids: Tensor, plan: RedundancyPlan
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(order, destination_rank, expert_of_slot)``.

        ``order`` permutes the assignments into expert-grouped, rank-contiguous
        slots; applying it is the whole of dispatch.  ``expert_of_slot`` gives the
        expert each destination slot computes, so the grouped GEMM can be launched
        without inspecting the data.
        """
        flat = expert_ids.reshape(-1)

        # Remaining capacity per (rank, expert), from the plan.
        remaining = [dict(h) for h in plan.holdings]
        dest = torch.empty_like(flat)
        # Assign each assignment to a rank that still owes tokens for its expert.
        cursor = {}
        for idx in range(flat.numel()):
            e = int(flat[idx])
            r = cursor.get(e)
            if r is None or remaining[r].get(e, 0) == 0:
                r = next(
                    (rr for rr in range(self.n_ranks) if remaining[rr].get(e, 0) > 0),
                    None,
                )
                if r is None:
                    raise RuntimeError(f"plan has no capacity left for expert {e}")
                cursor[e] = r
            remaining[r][e] -= 1
            dest[idx] = r

        # Sort by (rank, expert) so each rank's slice is contiguous and each
        # expert's rows inside it are contiguous: exactly a grouped GEMM.
        key = dest.to(torch.int64) * self.n_experts + flat.to(torch.int64)
        order = torch.argsort(key, stable=True)
        return order, dest, flat[order]

    def dispatch(self, tokens: Tensor, order: Tensor) -> Tensor:
        """Fused permute: one gather into expert-grouped destination slots."""
        return tokens.index_select(0, order)

    def combine(self, expert_out: Tensor, order: Tensor) -> Tensor:
        """Fused unpermute: the exact inverse of :meth:`dispatch`."""
        out = torch.empty_like(expert_out)
        return out.index_copy_(0, order, expert_out)

    def static_shape(self, tokens_per_rank: int) -> tuple[int, ...]:
        """The computation shape every rank uses, known before launch."""
        return (tokens_per_rank,)
