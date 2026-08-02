"""Phase 1 gates for Kimi Delta Attention (paper section 2.1.1)."""

from __future__ import annotations

import math

import pytest
import torch

from kimi3.config import KDAConfig
from kimi3.modules.kda import KimiDeltaAttention
from kimi3.modules.kda_ref import (
    kda_chunkwise,
    kda_recurrent,
    kda_step,
    max_reciprocal_decay,
    safe_chunk_size,
)
from kimi3.modules.norm import l2_normalize

BF16_MAX = 3.3895313892515355e38


def make_inputs(
    b: int = 2,
    h: int = 3,
    t: int = 64,
    dk: int = 16,
    dv: int = 16,
    *,
    g_min: float = -5.0,
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    q = l2_normalize(torch.randn(b, h, t, dk, dtype=dtype, generator=gen))
    k = l2_normalize(torch.randn(b, h, t, dk, dtype=dtype, generator=gen))
    v = torch.randn(b, h, t, dv, dtype=dtype, generator=gen)
    g = g_min * torch.sigmoid(torch.randn(b, h, t, dk, dtype=dtype, generator=gen))
    beta = torch.sigmoid(torch.randn(b, h, t, dtype=dtype, generator=gen))
    return q, k, v, g, beta


# --- the central equivalence ------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 2, 4, 8, 16, 32, 64])
def test_chunkwise_equals_recurrence(chunk: int) -> None:
    q, k, v, g, beta = make_inputs()
    o_ref, s_ref = kda_recurrent(q, k, v, g, beta)
    o_chunk, s_chunk = kda_chunkwise(q, k, v, g, beta, chunk_size=chunk)
    assert torch.allclose(o_chunk, o_ref, rtol=1e-9, atol=1e-12)
    assert torch.allclose(s_chunk, s_ref, rtol=1e-9, atol=1e-12)


def test_chunkwise_honours_initial_state() -> None:
    q, k, v, g, beta = make_inputs()
    s0 = torch.randn(2, 3, 16, 16, dtype=torch.float64) * 0.1
    o_ref, s_ref = kda_recurrent(q, k, v, g, beta, initial_state=s0)
    o_chunk, s_chunk = kda_chunkwise(q, k, v, g, beta, chunk_size=16, initial_state=s0)
    assert torch.allclose(o_chunk, o_ref, rtol=1e-9, atol=1e-12)
    assert torch.allclose(s_chunk, s_ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 4, 8, 16, 32, 64])
def test_document_resets(chunk: int) -> None:
    """Packed documents must not leak state across boundaries -- the property
    KCP relies on when it reconstructs states across ranks."""
    q, k, v, g, beta = make_inputs()
    s0 = torch.randn(2, 3, 16, 16, dtype=torch.float64) * 0.1
    reset = torch.zeros(2, 64, dtype=torch.bool)
    reset[:, 0] = True
    reset[0, 23] = True
    reset[0, 48] = True
    reset[1, 16] = True
    reset[1, 40] = True
    o_ref, s_ref = kda_recurrent(q, k, v, g, beta, initial_state=s0, reset_mask=reset)
    o_chunk, s_chunk = kda_chunkwise(
        q, k, v, g, beta, chunk_size=chunk, initial_state=s0, reset_mask=reset
    )
    assert torch.allclose(o_chunk, o_ref, rtol=1e-9, atol=1e-12)
    assert torch.allclose(s_chunk, s_ref, rtol=1e-9, atol=1e-12)


def test_reset_isolates_documents() -> None:
    """A document's outputs are identical whether or not other documents precede
    it in the packed sequence."""
    q, k, v, g, beta = make_inputs(b=1, t=32)
    reset = torch.zeros(1, 32, dtype=torch.bool)
    reset[0, 0] = True
    reset[0, 16] = True
    packed, _ = kda_recurrent(q, k, v, g, beta, reset_mask=reset)
    alone, _ = kda_recurrent(
        q[:, :, 16:], k[:, :, 16:], v[:, :, 16:], g[:, :, 16:], beta[:, :, 16:]
    )
    assert torch.allclose(packed[:, :, 16:], alone, rtol=1e-9, atol=1e-12)


def test_step_matches_sequence() -> None:
    """Token-at-a-time decoding reproduces the parallel forward exactly."""
    q, k, v, g, beta = make_inputs(t=16)
    o_ref, s_ref = kda_recurrent(q, k, v, g, beta)
    state = torch.zeros(2, 3, 16, 16, dtype=torch.float64)
    outs = []
    for i in range(16):
        o, state = kda_step(
            q[:, :, i], k[:, :, i], v[:, :, i], g[:, :, i], beta[:, :, i], state
        )
        outs.append(o)
    assert torch.allclose(torch.stack(outs, dim=2), o_ref, rtol=1e-9, atol=1e-12)
    assert torch.allclose(state, s_ref, rtol=1e-9, atol=1e-12)


def test_chunk_states_are_the_prefix_states() -> None:
    """``return_chunk_states`` must hand back exactly the state entering each
    chunk -- the quantity KDA Context Parallelism reconstructs."""
    q, k, v, g, beta = make_inputs(t=48)
    _, _, states = kda_chunkwise(
        q, k, v, g, beta, chunk_size=16, return_chunk_states=True
    )
    assert len(states) == 3
    for i, entering in enumerate(states):
        _, s_prefix = kda_recurrent(
            q[:, :, : i * 16],
            k[:, :, : i * 16],
            v[:, :, : i * 16],
            g[:, :, : i * 16],
            beta[:, :, : i * 16],
        )
        assert torch.allclose(entering, s_prefix, rtol=1e-9, atol=1e-12)


# --- the lower-bounded decay (Eq. 5) ---------------------------------------


def test_decay_is_lower_bounded() -> None:
    cfg = KDAConfig(num_heads=4, head_dim_k=8, head_dim_v=8, alpha_rank=8)
    layer = KimiDeltaAttention(32, cfg)
    x = torch.randn(3, 20, 32) * 5.0            # deliberately large activations
    g = layer.log_decay(x)
    assert torch.all(g > cfg.g_min)
    assert torch.all(g < 0.0)
    alpha = g.exp()
    assert torch.all(alpha >= math.exp(cfg.g_min))
    assert torch.all(alpha < 1.0)


def test_decay_initialisation_targets_alpha_init() -> None:
    cfg = KDAConfig(num_heads=4, head_dim_k=8, head_dim_v=8, alpha_rank=8, alpha_init=0.99)
    layer = KimiDeltaAttention(32, cfg)
    g = layer.log_decay(torch.randn(4, 10, 32))
    # The up-projection is zero-initialised, so the decay starts exactly at the
    # configured retention factor regardless of the input.
    assert torch.allclose(g.exp(), torch.full_like(g, cfg.alpha_init), atol=1e-6)


def test_tile_reciprocal_fits_bf16() -> None:
    """The paper's claim: with g_min = -5 and 16-token tiles, 1/Gamma stays inside
    the BF16 range, so even diagonal tiles can use dense Tensor-Core matmuls."""
    assert max_reciprocal_decay(-5.0, 16) == pytest.approx(math.exp(80), rel=1e-9)
    assert max_reciprocal_decay(-5.0, 16) < BF16_MAX
    # A 64-wide chunk without the tile split would not fit.
    assert max_reciprocal_decay(-5.0, 64) > BF16_MAX
    assert safe_chunk_size(-5.0, torch.bfloat16) == 16
    assert safe_chunk_size(-5.0, torch.float32) == 16


def test_unbounded_decay_would_overflow() -> None:
    """Kimi Linear's negative-softplus parameterisation is unbounded below; over a
    16-token tile it can overflow where K3's scaled sigmoid cannot."""
    z = torch.tensor([8.0])
    softplus_decay = -torch.nn.functional.softplus(z)      # ~ -8 per step
    assert float((-softplus_decay * 16).exp()) == float("inf")
    k3_decay = -5.0 * torch.sigmoid(z)
    assert float((-k3_decay * 16).exp()) < BF16_MAX


def test_chunkwise_in_float32_is_accurate_at_the_safe_tile() -> None:
    q, k, v, g, beta = make_inputs(t=128)
    o_ref, _ = kda_recurrent(q, k, v, g, beta)
    o32, _ = kda_chunkwise(
        q.float(), k.float(), v.float(), g.float(), beta.float(), chunk_size=16
    )
    rel = (o32.double() - o_ref).abs().max() / o_ref.abs().max()
    assert rel < 2e-5


# --- the module -------------------------------------------------------------


def test_module_forward_shapes_and_cache() -> None:
    cfg = KDAConfig(num_heads=4, head_dim_k=16, head_dim_v=16, alpha_rank=16)
    layer = KimiDeltaAttention(64, cfg).eval()
    x = torch.randn(2, 24, 64)
    out, state = layer(x)
    assert out.shape == (2, 24, 64)
    assert state.shape == (2, 4, 16, 16)


def test_module_decoding_matches_prefill() -> None:
    """Incremental decoding through the cache must reproduce a full forward,
    including the ShortConv windows."""
    torch.manual_seed(0)
    cfg = KDAConfig(num_heads=2, head_dim_k=8, head_dim_v=8, alpha_rank=8, use_triton=False)
    layer = KimiDeltaAttention(32, cfg).eval()
    for p in layer.parameters():
        torch.nn.init.normal_(p, std=0.05)
    layer.q_conv.reset_parameters()
    layer.k_conv.reset_parameters()
    layer.v_conv.reset_parameters()

    x = torch.randn(1, 12, 32)
    with torch.no_grad():
        full, _ = layer(x)
        cache = layer.init_cache(1)
        steps = [layer(x[:, i : i + 1], cache=cache)[0] for i in range(12)]
    incremental = torch.cat(steps, dim=1)
    assert torch.allclose(incremental, full, atol=1e-4, rtol=1e-4)


def test_effective_chunk_is_the_paper_tile() -> None:
    cfg = KDAConfig(chunk_size=64, tile_size=16, g_min=-5.0)
    layer = KimiDeltaAttention(64, KDAConfig(**{**cfg.__dict__, "num_heads": 4,
                                               "head_dim_k": 16, "head_dim_v": 16,
                                               "alpha_rank": 16}))
    assert layer.effective_chunk_size(torch.float32) == 16
    assert layer.effective_chunk_size(torch.bfloat16) == 16


def test_gradients_flow_everywhere() -> None:
    cfg = KDAConfig(num_heads=2, head_dim_k=8, head_dim_v=8, alpha_rank=8, use_triton=False)
    layer = KimiDeltaAttention(32, cfg)
    out, _ = layer(torch.randn(2, 16, 32))
    out.square().mean().backward()
    missing = [n for n, p in layer.named_parameters() if p.grad is None]
    # alpha_up is zero-initialised but still receives gradient (LoRA convention);
    # alpha_down cannot until alpha_up moves, which is expected on step 0.
    assert missing == [], f"no gradient reached: {missing}"
    assert layer.alpha_up.weight.grad.abs().sum() > 0
