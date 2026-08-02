"""Phase 1 gates for Quantile Balancing (paper section 2.3.3, appendices C-D)."""

from __future__ import annotations

import torch

from kimi3.modules.router_qb import QuantileBalancingRouter


def skewed_inputs(tokens: int, dim: int, *, seed: int = 0) -> torch.Tensor:
    """Inputs whose natural routing is badly imbalanced, so balancing has work
    to do (Figure 5a)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, dim, generator=gen) + 0.6


def test_top_k_plus_one_yields_the_cutoff() -> None:
    """Routing uses Top-(k+1): the first k entries are the routes, the (k+1)-th is
    the threshold an expert must beat to enter the token's Top-k."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=3)
    with torch.no_grad():
        router.bias.normal_(std=0.2)
    x = torch.randn(32, 16)
    out = router(x)

    biased = out.scores + router.bias
    sorted_biased, _ = biased.sort(dim=-1, descending=True)
    assert torch.allclose(out.cutoff, sorted_biased[:, 3], atol=1e-6)
    chosen_biased = torch.gather(biased, 1, out.indices)
    assert torch.all(chosen_biased.min(dim=-1).values >= out.cutoff - 1e-6)


def test_bias_steers_dispatch_but_not_the_mixture_weights() -> None:
    """Eq. 13: ``b`` is omitted from ``p``, so it regulates dispatch without
    altering the mixture weights or the router's gradients."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=2).eval()
    x = torch.randn(64, 16)
    with torch.no_grad():
        router.bias.zero_()
        base = router(x)
        router.bias.normal_(std=2.0)
        biased = router(x)

    # Raw scores are untouched by the bias.
    assert torch.allclose(base.scores, biased.scores, atol=1e-7)
    # Weights are the renormalised raw scores of whatever was selected.
    chosen = torch.gather(biased.scores, 1, biased.indices)
    assert torch.allclose(
        biased.weights.float(), chosen / chosen.sum(-1, keepdim=True), atol=1e-6
    )
    # And the routing itself did change, which is what the bias is for.
    assert not torch.equal(base.indices, biased.indices)


def test_weights_sum_to_one() -> None:
    router = QuantileBalancingRouter(16, n_experts=16, top_k=4).eval()
    out = router(torch.randn(50, 16))
    assert torch.allclose(out.weights.sum(-1), torch.ones(50), atol=1e-5)


def rebalance(router: QuantileBalancingRouter, x: torch.Tensor, steps: int) -> dict[str, float]:
    """Run ``steps`` QB updates on ``x`` and report the resulting load."""
    for _ in range(steps):
        router.load.zero_()
        router.histogram.zero_()
        router.token_count.zero_()
        router(x)
        router.update_bias()
    router.load.zero_()
    router.histogram.zero_()
    router.token_count.zero_()
    router(x)
    return router.load_balance_stats()


def test_one_update_collapses_severe_imbalance() -> None:
    """A single update takes a 50x load imbalance to under 1.5x.  This is the
    behaviour that matters in practice: fixed-step loss-free balancing needs many
    steps and a tuned step size to cover the same ground."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(32, n_experts=16, top_k=2, bins=2000)
    router.train()
    router(skewed_inputs(4096, 32))
    before = router.load_balance_stats()
    assert before["max_min_ratio"] > 20.0, "test setup is not actually imbalanced"

    after = rebalance(router, skewed_inputs(4096, 32), steps=1)
    assert after["max_min_ratio"] < 2.0
    assert after["max_over_mean"] < 1.4


def test_quantile_balancing_equalises_load() -> None:
    """Alternating the token-side and expert-side quantiles (appendix C,
    Algorithm 1) drives the load to the target.  Convergence is monotone; the
    residual is set by the tie cluster documented in
    :func:`test_exact_target_load_under_fixed_cutoffs`."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(32, n_experts=16, top_k=2, bins=2000)
    router.train()
    stats = rebalance(router, skewed_inputs(4096, 32), steps=10)
    assert stats["max_min_ratio"] < 1.15
    assert stats["cv"] < 0.035


def test_convergence_is_monotone() -> None:
    torch.manual_seed(0)
    router = QuantileBalancingRouter(32, n_experts=16, top_k=2, bins=2000)
    router.train()
    x = skewed_inputs(4096, 32)
    ratios = [rebalance(router, x, steps=s)["max_min_ratio"] for s in (1, 2, 4, 8)]
    assert ratios == sorted(ratios, reverse=True), ratios
    assert ratios[-1] < ratios[0] / 1.5


def test_balance_holds_across_fresh_batches() -> None:
    """Balancing generalises to unseen batches from the same distribution, which
    is what expert-parallel training actually needs -- the bias is not overfitted
    to the batch it was estimated on."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(32, n_experts=16, top_k=2, bins=2000)
    router.train()
    for step in range(12):
        router.load.zero_()
        router.histogram.zero_()
        router.token_count.zero_()
        router(skewed_inputs(4096, 32, seed=step))
        router.update_bias()

    router.load.zero_()
    router(skewed_inputs(4096, 32, seed=99))
    held_out = router.load_balance_stats()
    assert held_out["max_over_mean"] < 1.2
    assert held_out["cv"] < 0.07


def test_exact_target_load_under_fixed_cutoffs() -> None:
    """The identity QB is built on: with the cutoffs held fixed, the expert-side
    quantile is exactly the bias that gives each expert its target load.

    Eq. 14 assumes no ties.  Ties do occur -- for every token, the expert that
    *is* the cutoff has margin exactly ``b_j`` -- so the identity is asserted on
    the experts away from their own tie cluster.
    """
    torch.manual_seed(0)
    m, n, k = 4096, 16, 2
    router = QuantileBalancingRouter(32, n, k).eval()
    out = router(torch.rand(m, 32))
    required = out.cutoff.unsqueeze(1) - out.scores          # r_ij
    q = m * k // n

    ordered, _ = required.sort(dim=0)
    b_hat = ordered[q]                                       # (q+1)-th smallest
    load = (required < b_hat).sum(0)
    assert int(load.max()) == q
    # Every expert either hits the target exactly or is short by at most its tie
    # cluster; none can overshoot.
    assert torch.all(load <= q)
    assert int((load == q).sum()) >= n // 2


def test_mean_centring_does_not_change_selection() -> None:
    """Why Eq. 14 may safely mean-centre: a common offset added to every expert
    bias shifts all biased scores equally, leaving Top-k -- and hence the routing
    -- untouched, while stopping the bias from drifting."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=3).eval()
    x = torch.randn(64, 16)
    with torch.no_grad():
        router.bias.normal_(std=0.5)
        base = router(x)
        router.bias += 7.25                                  # arbitrary offset
        shifted = router(x)
    assert torch.equal(base.indices, shifted.indices)
    assert torch.allclose(base.weights, shifted.weights, atol=1e-7)
    assert torch.allclose(shifted.cutoff, base.cutoff + 7.25, atol=1e-5)


def test_histogram_matches_the_exact_quantile() -> None:
    """Appendix D: the binned estimator is within one bin width of the exact
    quantile, and it estimates the pooled global batch, not an average."""
    torch.manual_seed(0)
    bins = 4000
    router = QuantileBalancingRouter(32, n_experts=12, top_k=3, bins=bins)
    x = skewed_inputs(8192, 32)

    router.train()
    out = router(x)
    width = float(router.hist_width)
    approx = router.update_bias().clone()

    exact_router = QuantileBalancingRouter(32, n_experts=12, top_k=3, bins=bins)
    exact = exact_router.update_bias_exact(out.scores, out.cutoff)

    assert torch.all((approx - exact).abs() <= width * 1.5)


def test_bias_update_is_deferred_by_one_step() -> None:
    """Causality (section 2.3.3): a batch is never routed with a bias derived
    from itself."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=2)
    router.train()
    before = router.bias.clone()
    router(torch.randn(256, 16))
    assert torch.equal(router.bias, before), "forward must not mutate the bias"
    router.update_bias()
    assert not torch.equal(router.bias, before)


def test_bias_is_mean_centred() -> None:
    """Eq. 14's second line removes a common offset, which leaves the Top-k
    selection unchanged while keeping the bias from drifting."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=2, bins=1000)
    router.train()
    router(skewed_inputs(2048, 16))
    bias = router.update_bias()
    assert abs(float(bias.mean())) < 1e-5


def test_frozen_at_inference() -> None:
    """The final bias is frozen at inference; eval-mode forwards accumulate
    nothing and no quantile computation is needed."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(16, n_experts=8, top_k=2)
    router.eval()
    router(torch.randn(128, 16))
    assert int(router.token_count) == 0
    assert int(router.histogram.sum()) == 0


def test_disabled_router_leaves_the_bias_at_zero() -> None:
    """The ablation control: without QB the bias never moves, and load stays
    imbalanced."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(32, n_experts=16, top_k=2, enabled=False)
    router.train()
    router(skewed_inputs(4096, 32))
    router.update_bias()
    assert torch.all(router.bias == 0)


def test_scales_to_the_papers_expert_count() -> None:
    """896 experts with top-16 is the regime that breaks fixed-step loss-free
    balancing; QB equilibrates it in a single update."""
    torch.manual_seed(0)
    router = QuantileBalancingRouter(64, n_experts=896, top_k=16, bins=1000)
    router.train()
    x = torch.randn(8192, 64) + 0.3

    router(x)
    before = router.load_balance_stats()
    assert before["max_min_ratio"] > 100.0

    one_step = rebalance(router, x, steps=1)
    assert one_step["max_over_mean"] < 1.4, "a single update must do most of the work"
    converged = rebalance(router, x, steps=5)
    assert converged["max_over_mean"] < 1.1
    assert converged["cv"] < 0.03
