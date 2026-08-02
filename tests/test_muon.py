"""Phase 2 gates for Per-Head Muon (paper section 2.5)."""

from __future__ import annotations

import torch

from kimi3.config import OptimConfig, load_config
from kimi3.model import Kimi3ForCausalLM
from kimi3.optim.muon import Muon, build_optimizer, muon_param_groups, newton_schulz


def singular_values(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(x)


def test_newton_schulz_collapses_the_spectrum() -> None:
    """The quintic iteration is tuned for speed, not exact convergence: it maps
    every singular value into a narrow band around 1 in a handful of steps rather
    than driving them to exactly 1.  That is all Muon needs -- the update's
    directions end up equally weighted."""
    torch.manual_seed(0)
    u, _, v = torch.linalg.svd(torch.randn(32, 16), full_matrices=False)
    g = u @ torch.diag(torch.logspace(0, -3, 16)) @ v          # condition number 1000

    sv = singular_values(newton_schulz(g, steps=8))
    assert float(sv.max() / sv.min()) < 2.0
    assert torch.all(sv > 0.5) and torch.all(sv < 1.5)


def test_newton_schulz_reaches_its_band_in_five_steps() -> None:
    """Five steps is the configured default: the spectrum is already inside its
    band, and further iterations move the band's edges only marginally."""
    torch.manual_seed(0)
    g = torch.randn(32, 16)
    five = singular_values(newton_schulz(g, steps=5))
    twenty = singular_values(newton_schulz(g, steps=20))
    assert abs(float(five.min() - twenty.min())) < 1e-2
    assert abs(float(five.max() - twenty.max())) < 1e-2
    assert float(five.max() / five.min()) < 2.0


def test_newton_schulz_is_scale_invariant() -> None:
    """The whole point: the update's direction survives, its magnitude is
    normalised away."""
    torch.manual_seed(0)
    g = torch.randn(24, 12)
    small = newton_schulz(g * 1e-4, steps=8)
    large = newton_schulz(g * 1e4, steps=8)
    assert torch.allclose(small, large, atol=1e-3)


def test_newton_schulz_batches() -> None:
    torch.manual_seed(0)
    g = torch.randn(5, 16, 8)
    o = newton_schulz(g, steps=8)
    assert o.shape == g.shape
    for head in o:
        sv = singular_values(head)
        assert float(sv.max() / sv.min()) < 2.0


def test_per_head_equalises_update_scale_across_heads() -> None:
    """Section 2.5's argument, made measurable.

    Build a projection whose heads have wildly different momentum magnitudes.
    Whole-matrix orthogonalisation normalises the matrix as a single coupled
    block, so the large head dominates the shared scale and the small heads come
    out far from orthogonal -- their updates are effectively shrunk.  Per-head
    orthogonalisation gives every head its own normalisation.
    """
    torch.manual_seed(0)
    heads, head_dim, in_dim = 4, 8, 16
    blocks = [torch.randn(head_dim, in_dim) * (10.0**i) for i in range(heads)]
    momentum = torch.cat(blocks, dim=0)

    whole = newton_schulz(momentum, steps=8).view(heads, head_dim, in_dim)
    per_head = newton_schulz(momentum.view(heads, head_dim, in_dim), steps=8)

    whole_norms = torch.tensor([float(b.norm()) for b in whole])
    head_norms = torch.tensor([float(b.norm()) for b in per_head])

    # Per-head: every head's update comes out at the same magnitude.
    assert float(head_norms.max() / head_norms.min()) < 1.2
    # Whole-matrix: the scales stay spread across orders of magnitude.
    assert float(whole_norms.max() / whole_norms.min()) > 20.0

    # And each per-head block has its own collapsed spectrum, which the
    # whole-matrix version achieves only for the dominant head.
    for block in per_head:
        sv = singular_values(block)
        assert float(sv.max() / sv.min()) < 2.0
    small_head = singular_values(whole[0])
    assert float(small_head.max()) < 0.2, "small head was left far from orthogonal"


def test_param_groups_tag_attention_projections() -> None:
    """Q/K/V projections carry their head count; embeddings, norms and the router
    go to AdamW."""
    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg)
    groups = muon_param_groups(model, cfg.train.optim)

    head_groups = [g for g in groups if g.get("num_heads")]
    assert head_groups, "no per-head groups were created"
    assert all(g["use_muon"] for g in head_groups)

    adamw = [g for g in groups if not g["use_muon"]]
    assert len(adamw) == 1
    adamw_params = {id(p) for p in adamw[0]["params"]}
    assert id(model.model.embed_tokens.weight) in adamw_params
    for router in model.model.routers():
        assert id(router.weight) in adamw_params

    # Every parameter lands in exactly one group.
    assigned = sum(len(g["params"]) for g in groups)
    assert assigned == len([p for p in model.parameters() if p.requires_grad])


def test_per_head_flag_is_respected() -> None:
    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg)
    off = muon_param_groups(model, OptimConfig(per_head=False))
    assert not any(g.get("num_heads") for g in off)


def test_optimizer_reduces_a_quadratic() -> None:
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(16, 8))
    target = torch.randn(16, 8)
    opt = Muon([{"params": [w], "use_muon": True, "num_heads": None}], lr=0.05, weight_decay=0.0)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = (w - target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] / 5


def test_adamw_branch_reduces_a_quadratic() -> None:
    torch.manual_seed(0)
    v = torch.nn.Parameter(torch.randn(32))
    target = torch.randn(32)
    opt = Muon(
        [{"params": [v], "use_muon": False, "num_heads": None}],
        adamw_lr=0.1,
        weight_decay=0.0,
    )
    first = None
    for _ in range(100):
        opt.zero_grad()
        loss = (v - target).pow(2).mean()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss.detach())
    assert float((v - target).pow(2).mean().detach()) < first / 5


def test_weight_clipping_bounds_growth() -> None:
    """Kimi K2's weight clipping, carried into K3 (section 3.3)."""
    w = torch.nn.Parameter(torch.randn(8, 8) * 100)
    opt = Muon(
        [{"params": [w], "use_muon": True, "num_heads": None}],
        lr=1e-6,
        weight_decay=0.0,
        weight_clip=1.0,
    )
    w.grad = torch.randn_like(w)
    opt.step()
    assert float(w.detach().pow(2).mean().sqrt()) <= 1.0 + 1e-5


def test_end_to_end_optimizer_builds_and_steps() -> None:
    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg)
    opt = build_optimizer(model, cfg.train.optim)
    ids = torch.randint(0, cfg.model.vocab_size, (1, 32))
    before = model.model.layers[0].attn.q_proj.weight.detach().clone()
    model(ids, labels=ids).loss.backward()
    opt.step()
    after = model.model.layers[0].attn.q_proj.weight
    assert not torch.allclose(before, after)
    assert torch.isfinite(after).all()
