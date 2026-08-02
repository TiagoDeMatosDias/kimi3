"""Gates for MXFP4/MXFP8 quantisation-aware training actually taking effect.

``apply_qat`` set a flag that no module read, so calling it did nothing while
appearing to enable QAT -- worse than not having the function, because a caller
would train in full precision believing otherwise. These tests exercise it
through the model, not through the quantisation helpers, so the gap cannot
silently reopen.
"""

from __future__ import annotations

import torch

from kimi3.config import MoEConfig
from kimi3.modules.moe import StableLatentMoE
from kimi3.quant.mxfp import apply_qat, mxfp4_quantize


def moe(**kw) -> StableLatentMoE:
    base = dict(n_routed=8, n_shared=2, top_k=2, latent_dim=16,
                expert_hidden=24, shared_hidden=24, qb_bins=64)
    base.update(kw)
    torch.manual_seed(0)
    return StableLatentMoE(32, MoEConfig(**base))


def test_qat_is_off_by_default() -> None:
    assert moe().experts.qat_enabled is False


def test_enabling_qat_changes_the_forward() -> None:
    """The test that would have caught the dead flag."""
    m = moe().eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        before = m(x).hidden
    apply_qat(m, enabled=True)
    with torch.no_grad():
        after = m(x).hidden
    assert not torch.allclose(before, after), "apply_qat had no effect on the forward"


def test_disabling_restores_exact_output() -> None:
    m = moe().eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        before = m(x).hidden
        apply_qat(m, enabled=True)
        m(x)
        apply_qat(m, enabled=False)
        after = m(x).hidden
    assert torch.equal(before, after)


def test_gradients_survive_quantisation() -> None:
    """Straight-through estimation is what makes it *aware* training: the forward
    sees deployment precision while the backward keeps a usable signal."""
    m = moe()
    apply_qat(m, enabled=True)
    m(torch.randn(2, 6, 32)).hidden.square().mean().backward()
    for name in ("gate", "up", "down"):
        g = getattr(m.experts, name).grad
        assert g is not None and float(g.abs().sum()) > 0, name


def test_master_weights_stay_in_full_precision() -> None:
    """Only the forward sees MXFP4; the stored parameters are untouched, which is
    what lets the optimizer keep making fine-grained updates."""
    m = moe()
    original = m.experts.gate.detach().clone()
    apply_qat(m, enabled=True)
    m(torch.randn(1, 4, 32))
    assert torch.equal(m.experts.gate.detach(), original)
    assert not torch.equal(mxfp4_quantize(original), original), "fixture is not quantisable"


def test_only_expert_weights_are_quantised() -> None:
    """Section 4.1.4 keeps non-expert components in higher precision."""
    m = moe()
    apply_qat(m, enabled=True)
    assert m.experts.qat_enabled is True
    for shared in m.shared:
        assert not getattr(shared, "qat_enabled", False)
    assert not getattr(m.router, "qat_enabled", False)


def test_quantisation_error_is_bounded() -> None:
    """QAT should perturb the output, not destroy it."""
    m = moe().eval()
    x = torch.randn(4, 8, 32)
    with torch.no_grad():
        clean = m(x).hidden
        apply_qat(m, enabled=True)
        quantised = m(x).hidden
    rel = float((quantised - clean).norm() / clean.norm())
    assert 0.0 < rel < 1.0, rel
