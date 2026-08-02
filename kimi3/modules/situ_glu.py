"""Sigmoid Tanh Unit GLU (paper section 2.3.2, Eq. 12; appendix B).

SwiGLU multiplies two unbounded factors, so coincident large coordinates produce
activation outliers and overflow risk in low precision.  SiTU-GLU applies the
smooth cap ``softcap(x, beta) = beta * tanh(x / beta)`` to the *linear* factor of
the Swish gate and, independently, to the up branch::

    SiTU-GLU(x) = [beta1 * tanh(W_g x / beta1) * sigmoid(W_g x)]
                  * [beta2 * tanh(W_u x / beta2)]

Both gate factors share the same ``W_g x`` pre-activation.  The sigmoid already
drives the negative response toward zero, so the cap mainly controls large
positive activations while preserving Swish's shape near the origin:

* near zero ``beta * tanh(z / beta) = z + O(z^3 / beta^2)`` (Eq. 18), so SiTU-GLU
  matches SwiGLU to first order;
* globally ``|SiTU-GLU(x)| <= beta1 * beta2`` (Eq. 19) -- 100 at the paper's
  ``beta1 = 4``, ``beta2 = 25``;
* it recovers SwiGLU pointwise as ``beta1, beta2 -> inf``.

Unlike hard clamping of the gate pre-activations, the smooth cap keeps gradients
non-zero away from the saturation boundary.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["SiTUGLU", "situ_glu", "softcap"]


def softcap(x: Tensor, beta: float) -> Tensor:
    """``beta * tanh(x / beta)`` -- smooth, bounded by ``beta``, identity near 0."""
    return beta * torch.tanh(x / beta)


def situ_glu(gate: Tensor, up: Tensor, beta_gate: float, beta_up: float) -> Tensor:
    """Apply the SiTU-GLU nonlinearity to pre-activations (Eq. 12)."""
    return softcap(gate, beta_gate) * torch.sigmoid(gate) * softcap(up, beta_up)


class SiTUGLU(nn.Module):
    """A gated feed-forward network using SiTU-GLU.

    ``dim_out`` defaults to ``dim_in``; the routed experts of Stable LatentMoE use
    the compact latent width for both, while shared experts use the model width.
    """

    def __init__(
        self,
        dim_in: int,
        hidden: int,
        dim_out: int | None = None,
        *,
        beta_gate: float = 4.0,
        beta_up: float = 25.0,
        bias: bool = False,
    ):
        super().__init__()
        dim_out = dim_out if dim_out is not None else dim_in
        self.beta_gate = beta_gate
        self.beta_up = beta_up
        self.gate_proj = nn.Linear(dim_in, hidden, bias=bias)
        self.up_proj = nn.Linear(dim_in, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(
            situ_glu(self.gate_proj(x), self.up_proj(x), self.beta_gate, self.beta_up)
        )

    def extra_repr(self) -> str:
        return f"beta_gate={self.beta_gate}, beta_up={self.beta_up}"


class SwiGLU(nn.Module):
    """SwiGLU baseline, kept for the ablation that motivates SiTU-GLU."""

    def __init__(self, dim_in: int, hidden: int, dim_out: int | None = None, *, bias: bool = False):
        super().__init__()
        dim_out = dim_out if dim_out is not None else dim_in
        self.gate_proj = nn.Linear(dim_in, hidden, bias=bias)
        self.up_proj = nn.Linear(dim_in, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim_out, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
