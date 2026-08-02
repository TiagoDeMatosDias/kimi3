"""Phase 1 gates for Stable LatentMoE (paper section 2.3, Eq. 11)."""

from __future__ import annotations

import pytest
import torch

from kimi3.config import MoEConfig, load_config
from kimi3.modules.moe import DenseFFN, StableLatentMoE
from kimi3.modules.situ_glu import situ_glu


def small_cfg(**kw) -> MoEConfig:
    base = dict(
        n_routed=8,
        n_shared=2,
        top_k=2,
        latent_dim=16,
        expert_hidden=24,
        shared_hidden=24,
        qb_bins=256,
    )
    base.update(kw)
    return MoEConfig(**base)


def test_forward_shape_and_routing() -> None:
    torch.manual_seed(0)
    moe = StableLatentMoE(32, small_cfg())
    x = torch.randn(2, 6, 32)
    out = moe(x)
    assert out.hidden.shape == (2, 6, 32)
    assert out.router is not None
    assert out.router.indices.shape == (12, 2)
    assert torch.allclose(out.router.weights.sum(-1), torch.ones(12), atol=1e-5)


def test_matches_an_independent_eq11_reference() -> None:
    """Transcribe Eq. 11 directly and check the dispatch implementation against it."""
    torch.manual_seed(0)
    cfg = small_cfg()
    moe = StableLatentMoE(32, cfg).eval()
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(std=0.2)
    x = torch.randn(3, 4, 32)

    with torch.no_grad():
        got = moe(x).hidden
        flat = x.reshape(-1, 32)
        route = moe.router(flat)
        latent = moe.down_proj(flat)

        # u = sum_{i in T_k(x)} p_i E_i^routed(W_down x)
        u = torch.zeros_like(latent)
        for t in range(flat.shape[0]):
            for slot in range(cfg.top_k):
                e = int(route.indices[t, slot])
                z = latent[t]
                h = situ_glu(
                    z @ moe.experts.gate[e],
                    z @ moe.experts.up[e],
                    cfg.situ_beta_gate,
                    cfg.situ_beta_up,
                )
                u[t] += route.weights[t, slot] * (h @ moe.experts.down[e])

        # y = sum_j E_j^shared(x) + W_up RMSNorm(u)
        want = moe.up_proj(moe.latent_norm(u))
        for expert in moe.shared:
            want = want + expert(flat)

    assert torch.allclose(got, want.view(3, 4, 32), atol=1e-5)


def test_latent_bottleneck_is_where_routed_experts_live() -> None:
    """Routed experts operate in the compact latent space, shared experts at full
    width -- that asymmetry is what makes 896 experts affordable."""
    cfg = small_cfg()
    moe = StableLatentMoE(32, cfg)
    assert moe.experts.gate.shape == (cfg.n_routed, cfg.latent_dim, cfg.expert_hidden)
    assert moe.experts.down.shape == (cfg.n_routed, cfg.expert_hidden, cfg.latent_dim)
    for shared in moe.shared:
        assert shared.gate_proj.in_features == 32


def routed_branch(moe: StableLatentMoE, x: torch.Tensor) -> torch.Tensor:
    """``W_up RMSNorm(u)`` -- the routed half of Eq. 11, isolated."""
    flat = x.reshape(-1, x.shape[-1])
    latent = moe.down_proj(flat)
    route = moe.router(flat)
    rows = torch.arange(flat.shape[0], device=x.device).repeat_interleave(moe.cfg.top_k)
    eo = moe.experts.forward_indexed(latent[rows], route.indices.reshape(-1))
    u = torch.zeros_like(latent)
    u.index_add_(0, rows, eo * route.weights.reshape(-1, 1))
    return moe.up_proj(moe.latent_norm(u))


def test_rmsnorm_before_up_projection_removes_scale_sensitivity() -> None:
    """Section 2.3.1: the RMSNorm between aggregation and up-projection makes the
    routed branch insensitive to the scale it arrives with -- which varies with
    the selected experts and their routing weights -- before it is combined with
    the full-width shared branch.

    The un-normalised branch passes that variation straight through; the
    normalised one is exactly invariant.
    """
    torch.manual_seed(0)
    x = torch.randn(4, 8, 32)

    for use_norm, expected in ((True, 1.0), (False, 50.0)):
        moe = StableLatentMoE(32, small_cfg(rmsnorm_before_up=use_norm)).eval()
        with torch.no_grad():
            base = routed_branch(moe, x)
            moe.experts.down.mul_(50.0)          # scale the routed experts only
            scaled = routed_branch(moe, x)
        ratio = float(scaled.abs().max() / base.abs().max())
        assert ratio == pytest.approx(expected, rel=1e-3), (use_norm, ratio)


def test_activations_stay_bounded_under_extreme_inputs() -> None:
    """SiTU-GLU inside the experts keeps the routed chain finite even when the
    inputs are far outside the training distribution."""
    torch.manual_seed(0)
    moe = StableLatentMoE(32, small_cfg()).eval()
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(std=1.0)
        out = moe(torch.randn(2, 8, 32) * 100)
    assert torch.isfinite(out.hidden).all()


def test_only_selected_experts_receive_gradient() -> None:
    """Sparsity must be real: an expert no token routed to gets no gradient."""
    torch.manual_seed(0)
    cfg = small_cfg(n_routed=8, top_k=1)
    moe = StableLatentMoE(16, cfg)
    x = torch.randn(1, 3, 16)
    out = moe(x)
    out.hidden.square().mean().backward()

    used = set(int(i) for i in out.router.indices.reshape(-1).tolist())
    grad = moe.experts.down.grad
    assert grad is not None
    touched = {e for e in range(cfg.n_routed) if float(grad[e].abs().sum()) > 0}
    assert touched <= used
    assert touched


def test_shared_experts_always_contribute() -> None:
    """Unlike routed experts, the shared experts are on every token's path."""
    torch.manual_seed(0)
    moe = StableLatentMoE(16, small_cfg())
    out = moe(torch.randn(2, 3, 16))
    out.hidden.square().mean().backward()
    for expert in moe.shared:
        assert expert.down_proj.weight.grad is not None
        assert float(expert.down_proj.weight.grad.abs().sum()) > 0


def test_grouped_dispatch_matches_dense_evaluation() -> None:
    """``forward_indexed`` groups rows by expert for a grouped GEMM; it must agree
    with evaluating every expert on every row and selecting."""
    torch.manual_seed(0)
    from kimi3.modules.moe import GroupedExperts

    experts = GroupedExperts(6, 8, 12, 8, beta_gate=4.0, beta_up=25.0)
    x = torch.randn(20, 8)
    ids = torch.randint(0, 6, (20,))
    got = experts.forward_indexed(x, ids)
    dense = experts.forward_all(x)                      # (n, tokens, dim)
    want = dense[ids, torch.arange(20)]
    assert torch.allclose(got, want, atol=1e-5)


def test_dispatch_is_permutation_invariant() -> None:
    """Grouping tokens by expert must not depend on their order in the batch."""
    torch.manual_seed(0)
    from kimi3.modules.moe import GroupedExperts

    experts = GroupedExperts(4, 8, 12, 8, beta_gate=4.0, beta_up=25.0)
    x = torch.randn(16, 8)
    ids = torch.randint(0, 4, (16,))
    perm = torch.randperm(16)
    direct = experts.forward_indexed(x, ids)
    shuffled = experts.forward_indexed(x[perm], ids[perm])
    assert torch.allclose(direct[perm], shuffled, atol=1e-6)


def test_dense_ffn_has_no_router() -> None:
    """The leading dense layer (Table 1: 1 dense layer) skips routing entirely."""
    ffn = DenseFFN(16, 32, small_cfg())
    out = ffn(torch.randn(2, 3, 16))
    assert out.hidden.shape == (2, 3, 16)
    assert out.router is None


def test_paper_sparsity() -> None:
    cfg = load_config("configs/k3_2p8t.yaml").model.moe
    assert cfg.n_routed == 896 and cfg.top_k == 16 and cfg.n_shared == 2
    assert cfg.n_routed / cfg.top_k == 56
    assert cfg.latent_dim * 2 == 7168          # latent is half the model width


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_top_k_variations(top_k: int) -> None:
    torch.manual_seed(0)
    moe = StableLatentMoE(16, small_cfg(top_k=top_k))
    out = moe(torch.randn(2, 4, 16))
    assert out.router.indices.shape[-1] == top_k
    # Selected experts are distinct per token.
    for row in out.router.indices:
        assert len(set(row.tolist())) == top_k
