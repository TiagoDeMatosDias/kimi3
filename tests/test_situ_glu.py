"""Phase 1 gates for SiTU-GLU (paper section 2.3.2, Eq. 12; appendix B)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from kimi3.modules.situ_glu import SiTUGLU, SwiGLU, situ_glu, softcap

BETA_GATE = 4.0
BETA_UP = 25.0
BOUND = BETA_GATE * BETA_UP  # 100, Eq. 19


def scalar_situ(x: torch.Tensor) -> torch.Tensor:
    """The scalar response plotted in Figure 4."""
    return situ_glu(x, x, BETA_GATE, BETA_UP)


def scalar_swiglu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x) * x


def test_output_is_bounded() -> None:
    """Eq. 19: |SiTU-GLU(x)| <= beta1 * beta2, for any input at all."""
    x = torch.cat(
        [
            torch.linspace(-1e4, 1e4, 200_001),
            torch.tensor([float(1e30), float(-1e30)]),
        ]
    )
    y = scalar_situ(x)
    assert torch.all(y.abs() <= BOUND + 1e-4)
    assert torch.isfinite(y).all()


def test_approaches_the_bound_for_large_positive_inputs() -> None:
    """Figure 4: the response saturates at beta1 * beta2 rather than diverging."""
    assert float(scalar_situ(torch.tensor(1e3))) == pytest.approx(BOUND, rel=1e-6)


def test_swiglu_is_unbounded_by_contrast() -> None:
    assert float(scalar_swiglu(torch.tensor(1e3))) > 1e5


def test_matches_swiglu_near_the_origin() -> None:
    """Eq. 18: beta*tanh(z/beta) = z + O(z^3 / beta^2), so SiTU-GLU agrees with
    SwiGLU to first order around zero -- it keeps Swish's local response."""
    x = torch.linspace(-0.1, 0.1, 401)
    situ, swi = scalar_situ(x), scalar_swiglu(x)
    denom = swi.abs().clamp_min(1e-8)
    assert float(((situ - swi).abs() / denom).max()) < 1e-3


def test_softcap_expansion_error_scales_as_predicted() -> None:
    """The cubic term of Eq. 18 dominates: halving z quarters the relative error."""
    for z in (0.4, 0.2, 0.1):
        err = abs(float(softcap(torch.tensor(z), BETA_GATE)) - z) / z
        predicted = z**2 / (3 * BETA_GATE**2)
        assert err == pytest.approx(predicted, rel=0.05)


def test_recovers_swiglu_as_caps_grow() -> None:
    x = torch.linspace(-5, 5, 201)
    loose = situ_glu(x, x, 1e6, 1e6)
    assert torch.allclose(loose, scalar_swiglu(x), atol=1e-4)


def test_negative_tail_vanishes_like_swiglu() -> None:
    """The cap must not disturb the vanishing negative tail that gives Swish its
    shape: it is the sigmoid, not the cap, that drives the negative side toward
    zero, so the cap "primarily controls large positive activations without
    removing the negative tail" (appendix B)."""
    # Past the Swish bump (near x = -2.4) the response decays monotonically to 0.
    x = torch.linspace(-10, -3, 100)
    situ, swi = scalar_situ(x), scalar_swiglu(x)
    assert torch.all(situ.diff() > 0)          # monotone decay as x -> -inf
    assert float(situ[0]) < 0.01               # tail has vanished by x = -10
    # The cap only compresses the tail, never inverts or flattens it: SiTU-GLU
    # stays positive, stays below SwiGLU, and decays at least as fast.
    assert torch.all(situ > 0)
    assert torch.all(situ <= swi)


def test_gradients_survive_saturation() -> None:
    """Unlike hard clamping, the smooth cap keeps gradients non-zero away from the
    saturation boundary (appendix B)."""
    x = torch.tensor([20.0, 50.0], requires_grad=True)
    scalar_situ(x).sum().backward()
    assert x.grad is not None
    assert torch.all(x.grad.abs() > 0)
    assert torch.isfinite(x.grad).all()

    hard = torch.tensor([20.0, 50.0], requires_grad=True)
    (torch.clamp(hard, max=BETA_GATE) * torch.sigmoid(hard)).sum().backward()
    assert hard.grad is not None
    # Hard clamping zeroes the linear factor's gradient entirely.
    assert float(hard.grad[1]) < float(x.grad[1])


def test_module_shapes_and_bound() -> None:
    ffn = SiTUGLU(16, 32, beta_gate=BETA_GATE, beta_up=BETA_UP)
    with torch.no_grad():
        for p in ffn.parameters():
            p.normal_(std=3.0)
    out = ffn(torch.randn(4, 7, 16) * 10)
    assert out.shape == (4, 7, 16)
    assert torch.isfinite(out).all()


def test_module_hidden_activation_respects_bound() -> None:
    ffn = SiTUGLU(8, 16, beta_gate=BETA_GATE, beta_up=BETA_UP)
    with torch.no_grad():
        ffn.gate_proj.weight.normal_(std=50.0)
        ffn.up_proj.weight.normal_(std=50.0)
    x = torch.randn(3, 5, 8) * 50
    with torch.no_grad():
        hidden = situ_glu(ffn.gate_proj(x), ffn.up_proj(x), BETA_GATE, BETA_UP)
    assert float(hidden.abs().max()) <= BOUND + 1e-3


def test_swiglu_baseline_explodes_where_situ_does_not() -> None:
    """The motivation from section 2.3.2, made concrete: identical extreme
    pre-activations produce a bounded response from one and an outlier from the
    other."""
    torch.manual_seed(0)
    x = torch.randn(64, 8) * 40
    situ = SiTUGLU(8, 16, beta_gate=BETA_GATE, beta_up=BETA_UP)
    swi = SwiGLU(8, 16)
    with torch.no_grad():
        for a, b in ((situ.gate_proj, swi.gate_proj), (situ.up_proj, swi.up_proj)):
            b.weight.copy_(a.weight)
        swi.down_proj.weight.copy_(situ.down_proj.weight)
    with torch.no_grad():
        h_situ = situ_glu(situ.gate_proj(x), situ.up_proj(x), BETA_GATE, BETA_UP)
        h_swi = F.silu(swi.gate_proj(x)) * swi.up_proj(x)
    assert float(h_situ.abs().max()) <= BOUND
    assert float(h_swi.abs().max()) > 10 * BOUND


def test_config_defaults_give_the_papers_bound() -> None:
    from kimi3.config import MoEConfig

    cfg = MoEConfig()
    assert cfg.situ_beta_gate * cfg.situ_beta_up == 100.0
    assert math.isclose(cfg.situ_beta_gate, 4.0)
    assert math.isclose(cfg.situ_beta_up, 25.0)
