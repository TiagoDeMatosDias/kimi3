"""Normalisation primitives.

K3 is RMSNorm-only: the backbone, the head-wise normalisation inside KDA (Eq. 6),
the key normalisation inside Attention Residuals (Eq. 9), the latent MoE
normalisation (section 2.3.1), and MoonViT-V2 (section 2.4) all use it.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["RMSNorm", "HeadRMSNorm", "l2_normalize", "rms_norm"]


def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """RMSNorm with an fp32 accumulation, regardless of the input dtype."""
    dtype = x.dtype
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    out = out.to(dtype)
    if weight is not None:
        out = out * weight
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, elementwise_affine: bool = True):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


class HeadRMSNorm(nn.Module):
    """RMSNorm applied independently to each attention head.

    Used on the KDA recurrent output before the output gate (Eq. 6).  The input is
    ``(..., heads, head_dim)`` and normalisation runs over ``head_dim`` alone, so
    a head with a large-magnitude state cannot dominate the gate.
    """

    def __init__(self, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, eps={self.eps}"


def l2_normalize(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """L2 normalisation of the KDA query/key vectors (Eq. 2).

    Unit-norm keys are what keep the delta-rule update ``I - beta k k^T`` a
    well-conditioned (contractive) operator.
    """
    dtype = x.dtype
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).sum(dim, keepdim=True) + eps)
    return out.to(dtype)
