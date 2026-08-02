"""Phase 1 gates for Gated MLA (paper section 2.1.2)."""

from __future__ import annotations

import torch

from kimi3.config import MLAConfig
from kimi3.modules.mla import GatedMLA


def build(dim: int = 32, **kw) -> GatedMLA:
    cfg = MLAConfig(
        num_heads=kw.pop("num_heads", 4),
        qk_head_dim=kw.pop("qk_head_dim", 8),
        v_head_dim=kw.pop("v_head_dim", 8),
        q_lora_rank=kw.pop("q_lora_rank", 16),
        kv_lora_rank=kw.pop("kv_lora_rank", 12),
        **kw,
    )
    torch.manual_seed(0)
    layer = GatedMLA(dim, cfg)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(std=0.1)
    return layer


def test_forward_shape() -> None:
    layer = build().eval()
    assert layer(torch.randn(2, 7, 32)).shape == (2, 7, 32)


def test_no_positional_parameters_exist() -> None:
    """NoPE: there is nothing positional to retune when extending the context --
    no rope frequencies, no decoupled rope head dimension, no YaRN scaling."""
    layer = build()
    names = {n.lower() for n, _ in layer.named_parameters()}
    names |= {n.lower() for n, _ in layer.named_buffers()}
    for banned in ("rope", "freq", "inv_freq", "pos", "alibi", "yarn"):
        assert not any(banned in n for n in names), f"found positional state: {banned}"
    assert layer.cfg.qk_head_dim * layer.cfg.num_heads == layer.cfg.qk_dim


def test_causality() -> None:
    """Changing a future token must not alter the present one's output."""
    layer = build().eval()
    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        base = layer(x)
        perturbed = x.clone()
        perturbed[:, 5:] += 10.0
        after = layer(perturbed)
    assert torch.allclose(base[:, :5], after[:, :5], atol=1e-5)
    assert not torch.allclose(base[:, 5:], after[:, 5:], atol=1e-5)


def test_latent_cache_is_small() -> None:
    """MLA caches the compressed latent, not per-head keys and values: the cache
    is ``kv_lora_rank`` wide instead of ``num_heads * head_dim``."""
    layer = build()
    cache = layer.init_cache(2)
    assert cache.kv_latent.shape[-1] == layer.cfg.kv_lora_rank
    assert layer.cfg.kv_lora_rank < layer.cfg.num_heads * layer.cfg.qk_head_dim


def test_incremental_decoding_matches_prefill() -> None:
    layer = build().eval()
    x = torch.randn(1, 10, 32)
    with torch.no_grad():
        full = layer(x)
        cache = layer.init_cache(1)
        steps = [layer(x[:, i : i + 1], cache=cache) for i in range(10)]
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


def test_output_gate_is_input_dependent_and_full_rank() -> None:
    """Eq. 7: the gate is a full-rank projection of the *input*, so each token
    modulates which channels it reads from global attention."""
    layer = build()
    assert layer.g_proj.weight.shape == (layer.cfg.v_dim, layer.dim)
    assert min(layer.g_proj.weight.shape) == layer.cfg.v_dim  # not a low-rank factor

    x1 = torch.randn(1, 4, 32)
    x2 = torch.randn(1, 4, 32)
    with torch.no_grad():
        g1 = torch.sigmoid(layer.g_proj(x1))
        g2 = torch.sigmoid(layer.g_proj(x2))
    assert not torch.allclose(g1, g2, atol=1e-3)
    assert torch.all((g1 > 0) & (g1 < 1))


def test_gate_can_suppress_the_attention_output() -> None:
    """A saturated-closed gate zeroes the global-attention contribution, which is
    the mechanism the gate exists to provide."""
    layer = build().eval()
    with torch.no_grad():
        layer.g_proj.weight.fill_(0.0)
        layer.g_proj.weight -= 1e4     # drive sigmoid to 0 for positive inputs
        out = layer(torch.ones(1, 4, 32))
    assert float(out.abs().max()) < 1e-3


def test_attention_output_kept_in_fp32_during_training() -> None:
    """Section 2.1.2 keeps the attention output in FP32 during training to correct
    flash attention's biased rounding error."""
    layer = build(attn_out_fp32=True)
    assert layer.cfg.attn_out_fp32
    layer.train()
    out = layer(torch.randn(2, 5, 32, dtype=torch.float32))
    assert out.dtype == torch.float32


def test_no_q_lora_variant() -> None:
    layer = build(q_lora_rank=None).eval()
    assert layer.q_proj is not None and layer.q_down is None
    assert layer(torch.randn(2, 5, 32)).shape == (2, 5, 32)


def test_gradients_flow() -> None:
    layer = build()
    layer(torch.randn(2, 6, 32)).square().mean().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name
