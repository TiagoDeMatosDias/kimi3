"""MXFP4 / MXFP8 quantisation-aware training (paper section 4.1.4).

MoE expert weights dominate K3's parameter memory -- 98.6% of the total -- so they
are the only thing worth quantising aggressively.  K3 puts them in MXFP4 with
activations in MXFP8, while every non-expert component (attention projections,
the latent MoE projections, shared experts, and the routers) stays in higher
precision.

The important design decision is *when*: quantisation-aware training runs
throughout the entire post-training stage, covering both SFT and RL, so the model
adapts to the precision loss rather than meeting it for the first time at
deployment.  During RL, rollout and training share the same quantisation scheme,
which eliminates the train-inference mismatch that otherwise makes the policy
gradient subtly wrong.

MX formats pair a small block of low-precision elements with a shared power-of-two
exponent (E8M0) scale.  Here: 32-element blocks, E2M1 elements for FP4 and E4M3
for FP8.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = [
    "mxfp4_quantize",
    "mxfp8_quantize",
    "MXFP4Linear",
    "apply_qat",
    "FakeQuant",
]

MX_BLOCK = 32

#: The representable magnitudes of E2M1 (FP4): sign plus these eight values.
_E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0


def _shared_exponent(x: Tensor, elem_max: float) -> Tensor:
    """E8M0 shared scale: the power of two that maps the block's amax to
    ``elem_max``."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    exp = torch.floor(torch.log2(amax / elem_max))
    return torch.exp2(exp)


def _blockify(x: Tensor, block: int) -> tuple[Tensor, int, tuple[int, ...]]:
    shape = tuple(x.shape)
    flat = x.reshape(-1, shape[-1])
    pad = (-shape[-1]) % block
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    return flat.view(flat.shape[0], -1, block), pad, shape


def mxfp4_quantize(x: Tensor, block: int = MX_BLOCK) -> Tensor:
    """Fake-quantise to MXFP4 (E2M1 elements, E8M0 shared scale)."""
    blocks, pad, shape = _blockify(x.float(), block)
    scale = _shared_exponent(blocks, _E2M1_MAX)
    scaled = (blocks / scale).clamp(-_E2M1_MAX, _E2M1_MAX)

    levels = _E2M1_LEVELS.to(x.device)
    idx = torch.bucketize(scaled.abs(), (levels[1:] + levels[:-1]) / 2)
    q = torch.sign(scaled) * levels[idx.clamp_max(levels.numel() - 1)]

    out = (q * scale).view(blocks.shape[0], -1)
    if pad:
        out = out[:, : shape[-1]]
    return out.reshape(shape).to(x.dtype)


def mxfp8_quantize(x: Tensor, block: int = MX_BLOCK) -> Tensor:
    """Fake-quantise to MXFP8 (E4M3 elements, E8M0 shared scale)."""
    blocks, pad, shape = _blockify(x.float(), block)
    scale = _shared_exponent(blocks, _E4M3_MAX)
    scaled = (blocks / scale).clamp(-_E4M3_MAX, _E4M3_MAX)
    fp8 = getattr(torch, "float8_e4m3fn", None)
    q = scaled.to(fp8).float() if fp8 is not None else scaled.round()
    out = (q * scale).view(blocks.shape[0], -1)
    if pad:
        out = out[:, : shape[-1]]
    return out.reshape(shape).to(x.dtype)


class FakeQuant(torch.autograd.Function):
    """Straight-through estimator: quantise forward, pass gradients through.

    This is what makes it quantisation-*aware* training rather than
    post-training quantisation -- the forward pass sees the deployment precision
    while the backward pass keeps a usable gradient signal.
    """

    @staticmethod
    def forward(ctx, x: Tensor, fn) -> Tensor:  # type: ignore[override]
        return fn(x)

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        return grad, None


def fake_quant(x: Tensor, fn) -> Tensor:
    return FakeQuant.apply(x, fn)


class MXFP4Linear(nn.Module):
    """Wraps a weight tensor so the forward pass sees MXFP4 weights and MXFP8
    activations, while the master copy stays in higher precision."""

    def __init__(self, weight: nn.Parameter, *, quantize_activations: bool = True):
        super().__init__()
        self.weight = weight
        self.quantize_activations = quantize_activations

    def forward(self, x: Tensor) -> Tensor:
        if self.quantize_activations:
            x = fake_quant(x, mxfp8_quantize)
        w = fake_quant(self.weight, mxfp4_quantize)
        return x @ w


def apply_qat(model: nn.Module, *, enabled: bool = True) -> nn.Module:
    """Enable QAT on MoE expert weights only.

    Non-expert components stay in higher precision, matching section 4.1.4.  The
    hook approach keeps the master weights intact so training, checkpointing, and
    the optimizer are unaffected.
    """
    from kimi3.modules.moe import GroupedExperts

    for module in model.modules():
        if isinstance(module, GroupedExperts):
            module.qat_enabled = enabled  # type: ignore[attr-defined]
    return model


def quantization_gap(model: nn.Module, inputs, loss_fn) -> dict[str, float]:
    """Measure the loss delta introduced by MXFP4 expert weights.

    Reported rather than assumed: the point of QAT is that this gap shrinks over
    training, and it is only meaningful if it is actually measured.
    """
    from kimi3.modules.moe import GroupedExperts

    with torch.no_grad():
        base = float(loss_fn(model, inputs))
        saved = []
        for module in model.modules():
            if isinstance(module, GroupedExperts):
                saved.append((module, module.gate.clone(), module.up.clone(), module.down.clone()))
                module.gate.copy_(mxfp4_quantize(module.gate))
                module.up.copy_(mxfp4_quantize(module.up))
                module.down.copy_(mxfp4_quantize(module.down))
        quantized = float(loss_fn(model, inputs))
        for module, g, u, d in saved:
            module.gate.copy_(g)
            module.up.copy_(u)
            module.down.copy_(d)
    return {"loss_fp": base, "loss_mxfp4": quantized, "gap": quantized - base}
