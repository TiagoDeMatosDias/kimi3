"""Causal depthwise short convolution used on the KDA q/k/v projections (Eq. 2).

A width-4 depthwise convolution gives each channel a small local receptive field
before the recurrence, which is where token-level "shift" information enters a
model that has no positional encoding at all.  The module carries an explicit
state so that decoding one token at a time is exact.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["ShortConv"]


class ShortConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 4, *, bias: bool = False):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            # Identity at initialisation: the convolution starts as a no-op so it
            # cannot perturb the carefully initialised decay dynamics.
            self.weight.zero_()
            self.weight[:, 0, -1] = 1.0
            if self.bias is not None:
                self.bias.zero_()

    def forward(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``x`` is ``(batch, seq, dim)``.

        Returns the convolved sequence and the trailing ``kernel_size - 1`` inputs,
        which are the state needed to continue the convolution on the next chunk
        or decoding step.
        """
        b, _, d = x.shape
        assert d == self.dim, f"expected width {self.dim}, got {d}"
        pad = self.kernel_size - 1
        xt = x.transpose(1, 2)  # (b, d, t)
        if state is None:
            left = xt.new_zeros(b, d, pad)
        else:
            left = state
        padded = torch.cat([left, xt], dim=-1) if pad else xt
        out = F.conv1d(padded, self.weight, self.bias, groups=self.dim)
        new_state = padded[..., -pad:] if pad else padded[..., :0]
        return out.transpose(1, 2), new_state

    def step(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Single-token update.  ``x`` is ``(batch, dim)``, ``state`` is
        ``(batch, dim, kernel_size - 1)``."""
        window = torch.cat([state, x.unsqueeze(-1)], dim=-1)
        out = (window * self.weight.squeeze(1)).sum(-1)
        if self.bias is not None:
            out = out + self.bias
        return out, window[..., 1:]

    def extra_repr(self) -> str:
        return f"dim={self.dim}, kernel_size={self.kernel_size}"
