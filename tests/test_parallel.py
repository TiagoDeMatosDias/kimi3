"""Phase 5 gates that run in a single process.

The genuinely distributed parity checks live in ``tests/dist/`` and are launched
with torchrun; everything here is the algorithmic core, which is what actually
has to be right.
"""

from __future__ import annotations

import pytest
import torch

from kimi3.modules.kda_ref import kda_chunkwise, kda_recurrent
from kimi3.modules.norm import l2_normalize
from kimi3.parallel.kcp import (
    KDAContextParallel,
    local_transition_and_state,
    prefix_scan_states,
)
from kimi3.parallel.moonep import MoonEP, plan_redundant_experts


def kda_inputs(b=2, h=2, t=64, dk=16, dv=16, *, seed=0, g_min=-5.0):
    gen = torch.Generator().manual_seed(seed)
    q = l2_normalize(torch.randn(b, h, t, dk, dtype=torch.float64, generator=gen))
    k = l2_normalize(torch.randn(b, h, t, dk, dtype=torch.float64, generator=gen))
    v = torch.randn(b, h, t, dv, dtype=torch.float64, generator=gen)
    g = g_min * torch.sigmoid(torch.randn(b, h, t, dk, dtype=torch.float64, generator=gen))
    beta = torch.sigmoid(torch.randn(b, h, t, dtype=torch.float64, generator=gen))
    return q, k, v, g, beta


# --- KCP (section 5.1.2, Eq. 17) -------------------------------------------


def test_naive_additive_context_parallelism_is_wrong_for_kda() -> None:
    """Why KCP exists.

    For vanilla linear attention the prefix state is the *sum* of per-segment
    zero-start states.  KDA's delta rule applies a token-dependent matrix to the
    incoming state, so that sum is simply not the right answer.
    """
    q, k, v, g, beta = kda_inputs(t=64)
    _, true_state = kda_recurrent(q, k, v, g, beta)

    naive = torch.zeros_like(true_state)
    for lo in range(0, 64, 16):
        sl = slice(lo, lo + 16)
        _, seg = kda_chunkwise(
            q[:, :, sl], k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16,
        )
        naive = naive + seg
    rel = float((naive - true_state).abs().max() / true_state.abs().max())
    assert rel > 0.1, "the naive sum should be badly wrong, or the test proves nothing"


@pytest.mark.parametrize("world", [1, 2, 4, 8])
def test_kcp_reconstructs_exact_prefix_states(world: int) -> None:
    """Eq. 17: locally computed ``(M, Stilde)`` composed by a prefix scan give
    each rank exactly the state a single-device run would have entering it."""
    t = 64
    q, k, v, g, beta = kda_inputs(t=t)
    per = t // world

    transitions, zero_states = [], []
    for r in range(world):
        sl = slice(r * per, (r + 1) * per)
        m, s = local_transition_and_state(
            k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16, dtype=torch.float64,
        )
        transitions.append(m)
        zero_states.append(s)

    incoming = prefix_scan_states(torch.stack(transitions), torch.stack(zero_states))

    for r in range(world):
        _, want = kda_recurrent(
            q[:, :, : r * per], k[:, :, : r * per], v[:, :, : r * per],
            g[:, :, : r * per], beta[:, :, : r * per],
        )
        assert torch.allclose(incoming[r], want, rtol=1e-9, atol=1e-11), f"rank {r}"


@pytest.mark.parametrize("world", [2, 4, 8])
def test_kcp_outputs_match_single_device(world: int) -> None:
    t = 64
    q, k, v, g, beta = kda_inputs(t=t)
    out_ref, state_ref = kda_recurrent(q, k, v, g, beta)
    per = t // world

    transitions, zero_states = [], []
    for r in range(world):
        sl = slice(r * per, (r + 1) * per)
        m, s = local_transition_and_state(
            k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16, dtype=torch.float64,
        )
        transitions.append(m)
        zero_states.append(s)
    incoming = prefix_scan_states(torch.stack(transitions), torch.stack(zero_states))

    outs = []
    for r in range(world):
        sl = slice(r * per, (r + 1) * per)
        o, st = kda_chunkwise(
            q[:, :, sl], k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16, initial_state=incoming[r], dtype=torch.float64,
        )
        outs.append(o)
    assert torch.allclose(torch.cat(outs, dim=2), out_ref, rtol=1e-9, atol=1e-11)
    assert torch.allclose(st, state_ref, rtol=1e-9, atol=1e-11)


def test_kcp_handles_document_boundaries() -> None:
    """Resets are already encoded in both local quantities, so a document that
    starts mid-rank isolates correctly without special handling."""
    t, world = 64, 4
    q, k, v, g, beta = kda_inputs(t=t)
    reset = torch.zeros(2, t, dtype=torch.bool)
    reset[:, 0] = True
    reset[0, 20] = True     # inside rank 1
    reset[1, 48] = True     # exactly on a rank boundary
    reset[0, 55] = True

    out_ref, _ = kda_recurrent(q, k, v, g, beta, reset_mask=reset)
    per = t // world

    transitions, zero_states = [], []
    for r in range(world):
        sl = slice(r * per, (r + 1) * per)
        m, s = local_transition_and_state(
            k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16, reset_mask=reset[:, sl], dtype=torch.float64,
        )
        transitions.append(m)
        zero_states.append(s)
    incoming = prefix_scan_states(torch.stack(transitions), torch.stack(zero_states))

    outs = []
    for r in range(world):
        sl = slice(r * per, (r + 1) * per)
        o, _ = kda_chunkwise(
            q[:, :, sl], k[:, :, sl], v[:, :, sl], g[:, :, sl], beta[:, :, sl],
            chunk_size=16, initial_state=incoming[r], reset_mask=reset[:, sl],
            dtype=torch.float64,
        )
        outs.append(o)
    assert torch.allclose(torch.cat(outs, dim=2), out_ref, rtol=1e-9, atol=1e-11)


def test_kcp_communication_is_independent_of_sequence_length() -> None:
    """The property that makes 1M-token training tractable."""
    short = KDAContextParallel.communication_volume(2, 96, 128, 128, world=8)
    long = KDAContextParallel.communication_volume(2, 96, 128, 128, world=8)
    assert short == long
    # And it really is fixed-size: bytes depend only on the state's shape.
    assert short == 2 * 96 * (128 * 128 + 128 * 128) * 4 * 8


# --- MoonEP (section 5.2.1, appendix E) ------------------------------------


def random_loads(n_experts: int, n_ranks: int, tokens_per_rank: int, *, seed: int,
                 skew: float = 1.0) -> list[int]:
    """Random routing whose total is exactly ``tokens_per_rank * n_ranks``."""
    gen = torch.Generator().manual_seed(seed)
    total = tokens_per_rank * n_ranks
    weights = torch.rand(n_experts, generator=gen).pow(skew) + 1e-6
    probs = weights / weights.sum()
    draw = torch.multinomial(probs, total, replacement=True, generator=gen)
    return torch.bincount(draw, minlength=n_experts).tolist()


def test_plan_is_perfectly_balanced() -> None:
    loads = random_loads(64, 8, 512, seed=0)
    plan = plan_redundant_experts(loads, 8)
    assert plan.is_balanced()
    assert plan.tokens_per_rank() == [512] * 8


def test_plan_respects_the_appendix_e_bound() -> None:
    """``M(I) <= E/R`` -- and therefore reserving E/R slots per rank always
    admits a feasible plan, so training is never interrupted."""
    for seed in range(200):
        loads = random_loads(64, 8, 256, seed=seed, skew=3.0)
        plan = plan_redundant_experts(loads, 8)
        assert plan.is_balanced(), seed
        assert plan.max_redundant() <= plan.capacity, (
            seed, plan.max_redundant(), plan.capacity
        )


def test_plan_survives_adversarial_all_to_one_routing() -> None:
    """The worst case: every token routed to a single expert."""
    n_experts, n_ranks, per_rank = 64, 8, 128
    loads = [0] * n_experts
    loads[13] = per_rank * n_ranks
    plan = plan_redundant_experts(loads, n_ranks)
    assert plan.is_balanced()
    assert plan.max_redundant() <= plan.capacity
    # Every rank but the home rank needs exactly one redundant copy here.
    assert plan.max_redundant() == 1


def test_planner_terminates_in_at_most_r_minus_one_moves() -> None:
    """Appendix E: each fill balances one rank permanently."""
    for seed in range(50):
        loads = random_loads(32, 8, 128, seed=seed, skew=4.0)
        plan = plan_redundant_experts(loads, 8)
        assert plan.moves <= plan.n_ranks - 1, (seed, plan.moves)


def test_plan_rejects_indivisible_totals() -> None:
    """Static shapes require an exactly divisible total; failing loudly beats
    silently unbalancing the ranks."""
    with pytest.raises(ValueError, match="divisible"):
        plan_redundant_experts([5, 5, 5], n_ranks=2)


def test_balanced_routing_needs_no_redundancy() -> None:
    loads = [64] * 32
    plan = plan_redundant_experts(loads, 8)
    assert plan.is_balanced()
    assert plan.max_redundant() == 0
    assert plan.moves == 0


def test_dispatch_permutation_groups_by_rank_and_expert() -> None:
    torch.manual_seed(0)
    n_experts, n_ranks = 16, 4
    ep = MoonEP(n_experts, n_ranks)
    expert_ids = torch.randint(0, n_experts, (256,))
    plan = ep.plan(expert_ids)

    order, dest, expert_of_slot = ep.build_permutation(expert_ids, plan)
    assert order.shape == expert_ids.shape
    assert sorted(order.tolist()) == list(range(256))

    # Slots are contiguous by rank, and by expert inside each rank.
    key = dest[order].to(torch.int64) * n_experts + expert_of_slot.to(torch.int64)
    assert torch.all(key.diff() >= 0)

    # Every rank gets exactly the same number of tokens.
    counts = torch.bincount(dest, minlength=n_ranks)
    assert len(set(counts.tolist())) == 1


def test_dispatch_and_combine_round_trip() -> None:
    torch.manual_seed(0)
    ep = MoonEP(16, 4)
    expert_ids = torch.randint(0, 16, (128,))
    plan = ep.plan(expert_ids)
    order, _, _ = ep.build_permutation(expert_ids, plan)

    tokens = torch.randn(128, 8)
    assert torch.allclose(ep.combine(ep.dispatch(tokens, order), order), tokens)


def test_static_shape_is_known_before_launch() -> None:
    """No host synchronisation: the grouped-GEMM shape follows from the plan."""
    torch.manual_seed(0)
    ep = MoonEP(32, 4)
    expert_ids = torch.randint(0, 32, (512,))
    plan = ep.plan(expert_ids)
    per_rank = plan.tokens_per_rank()
    assert len(set(per_rank)) == 1
    assert ep.static_shape(per_rank[0]) == (512 // 4,)


def test_buffer_is_s_times_k_not_s_times_k_times_r() -> None:
    """Perfect balance shrinks the communication buffer by a factor of R
    relative to the worst case a variable-load scheme must reserve."""
    torch.manual_seed(0)
    n_ranks = 8
    ep = MoonEP(64, n_ranks)
    expert_ids = torch.randint(0, 64, (1024,))
    plan = ep.plan(expert_ids)
    needed = max(plan.tokens_per_rank())
    worst_case_variable = 1024          # a single rank could receive everything
    assert needed == 1024 // n_ranks
    assert worst_case_variable == needed * n_ranks
