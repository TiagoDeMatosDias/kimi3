"""Block-wise FP8 activation quantisation (paper section 5.2.2).

Most saved activations in K3 pre-training are stored block-wise FP8 rather than
BF16, halving their footprint.  Block-wise -- a scale per group of channels
rather than per tensor -- is what makes 4-bit-exponent formats usable on
activations whose dynamic range varies a lot across channels: one outlier channel
would otherwise crush the resolution of every other channel sharing its scale.

The storage policy is expressed here; which tensors use it is decided by the
activation manager, on a per-tensor basis.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["BlockFP8", "quantize_blockwise", "dequantize_blockwise", "fp8_dtype"]

#: e4m3 is the activation format: more mantissa, less range than e5m2, which is
#: the right trade once a per-block scale supplies the range.
_E4M3_MAX = 448.0


def fp8_dtype() -> torch.dtype:
    return getattr(torch, "float8_e4m3fn", torch.int8)


@dataclass
class BlockFP8:
    """A quantised tensor plus its per-block scales."""

    data: Tensor
    scales: Tensor
    shape: tuple[int, ...]
    block_size: int
    orig_dtype: torch.dtype

    def nbytes(self) -> int:
        return self.data.numel() + self.scales.numel() * 4

    def dequantize(self) -> Tensor:
        return dequantize_blockwise(self)


def quantize_blockwise(x: Tensor, block_size: int = 128) -> BlockFP8:
    """Quantise along the last dimension in blocks of ``block_size``."""
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    flat = x.reshape(-1, orig_shape[-1]).float()
    n, d = flat.shape
    pad = (-d) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(n, -1, block_size)

    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scales = amax / _E4M3_MAX
    q = (blocks / scales).clamp(-_E4M3_MAX, _E4M3_MAX)

    dtype = fp8_dtype()
    if dtype == torch.int8:  # pragma: no cover - older torch without fp8
        q = q.round().clamp(-127, 127).to(torch.int8)
        scales = scales * (_E4M3_MAX / 127.0)
    else:
        q = q.to(dtype)
    return BlockFP8(q, scales.squeeze(-1), orig_shape, block_size, orig_dtype)


def dequantize_blockwise(q: BlockFP8) -> Tensor:
    n = q.data.shape[0]
    blocks = q.data.float().view(n, -1, q.block_size)
    out = (blocks * q.scales.unsqueeze(-1)).view(n, -1)
    d = q.shape[-1]
    return out[:, :d].reshape(q.shape).to(q.orig_dtype)


def quantization_error(x: Tensor, block_size: int = 128) -> float:
    """Relative error of a quantise/dequantise round trip."""
    y = dequantize_blockwise(quantize_blockwise(x, block_size))
    return float((y - x).norm() / x.norm().clamp_min(1e-12))
