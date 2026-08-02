"""MoonViT-V2 (paper section 2.4).

The headline departure from Kimi K2.5 is that this encoder is trained **entirely
from scratch under next-token prediction** -- no SigLIP initialisation, no
contrastive pre-training.  Prior practice assumed a contrastively pre-trained
encoder gives the model a head start; K3 drops it primarily for *training
stability*.  When a pre-trained encoder is attached to the LLM, joint
optimisation becomes unstable: the SigLIP-initialised tower shows persistently
higher gradient norms with frequent spikes, while the from-scratch tower stays
stable throughout (Figure 6).  Training under next-token prediction also lets the
language-modelling objective shape the visual representations directly, rather
than a contrastive loss that favours global semantics over the fine-grained
textual and structural cues the model actually needs.  The paper finds
MoonViT-V2 matches the SigLIP-initialised baseline on vision evaluations, so the
contrastive stage buys nothing at scale.

Three architectural choices follow from the stability goal:

* **RMSNorm and no bias terms anywhere** in the linear and attention projections.
* **Factorised attention** -- an intra-frame spatial pass then an inter-frame
  temporal pass -- with temporal pooling compressing tokens along time.  Images
  and videos share *all* parameters, so a video is just a stack of frames.
* **2x2 pixel shuffle** before projection, cutting visual tokens by 4x and
  keeping inputs up to 3584x3584 affordable inside the 1M-token context.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kimi3.config import ViTConfig
from kimi3.modules.norm import RMSNorm

__all__ = ["MoonViTV2", "pixel_shuffle", "pixel_unshuffle", "ViTBlock"]


def pixel_shuffle(x: Tensor, factor: int) -> Tensor:
    """Fold a ``factor x factor`` spatial neighbourhood into the channel axis.

    ``(B, H, W, C) -> (B, H/f, W/f, C * f * f)``.  Information is rearranged, not
    discarded, which is why the token count drops by ``f^2`` without losing
    detail the projector can recover.
    """
    b, h, w, c = x.shape
    if h % factor or w % factor:
        raise ValueError(f"({h}, {w}) is not divisible by pixel-shuffle factor {factor}")
    x = x.view(b, h // factor, factor, w // factor, factor, c)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(b, h // factor, w // factor, c * factor * factor)


def pixel_unshuffle(x: Tensor, factor: int) -> Tensor:
    """Inverse of :func:`pixel_shuffle`."""
    b, h, w, c = x.shape
    c_out = c // (factor * factor)
    x = x.view(b, h, w, factor, factor, c_out)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(b, h * factor, w * factor, c_out)


class ViTAttention(nn.Module):
    """Bias-free multi-head self-attention.

    One instance serves both the spatial and the temporal pass: images and videos
    are processed with fully shared parameters, so factorisation costs no extra
    weights.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        shape = (b, n, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)   # bidirectional
        return self.o_proj(out.transpose(1, 2).reshape(b, n, d))


class ViTBlock(nn.Module):
    def __init__(self, cfg: ViTConfig, eps: float = 1e-6):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps)
        self.attn = ViTAttention(cfg.dim, cfg.num_heads)
        self.mlp_norm = RMSNorm(cfg.dim, eps)
        self.fc1 = nn.Linear(cfg.dim, cfg.mlp_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_hidden, cfg.dim, bias=False)
        self.factorized = cfg.factorized_attention

    def forward(self, x: Tensor, *, frames: int = 1) -> Tensor:
        """``x`` is ``(batch, frames * tokens_per_frame, dim)``."""
        b, n, d = x.shape
        if self.factorized and frames > 1:
            per_frame = n // frames
            # Intra-frame spatial pass: each frame attends within itself.
            spatial = x.view(b * frames, per_frame, d)
            x = x + self.attn(self.attn_norm(spatial)).view(b, n, d)
            # Inter-frame temporal pass: each spatial position attends across time.
            temporal = (
                x.view(b, frames, per_frame, d)
                .transpose(1, 2)
                .reshape(b * per_frame, frames, d)
            )
            temporal = self.attn(self.attn_norm(temporal))
            x = x + temporal.view(b, per_frame, frames, d).transpose(1, 2).reshape(b, n, d)
        else:
            x = x + self.attn(self.attn_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.mlp_norm(x))))


class MoonViTV2(nn.Module):
    """The vision tower.  Roughly 401M parameters at the paper's configuration."""

    def __init__(self, cfg: ViTConfig, eps: float = 1e-6):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(
            cfg.in_channels, cfg.dim, kernel_size=cfg.patch_size,
            stride=cfg.patch_size, bias=False,
        )
        self.blocks = nn.ModuleList(ViTBlock(cfg, eps) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, eps)
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, std=0.02)
            assert getattr(module, "bias", None) is None, (
                "MoonViT-V2 removes all bias terms from its linear and attention "
                "projections (paper section 2.4)"
            )

    def patchify(self, pixels: Tensor) -> tuple[Tensor, int, int]:
        """``(B, C, H, W) -> ((B, H', W', D), H', W')``."""
        feats = self.patch_embed(pixels)                 # (b, d, h', w')
        b, d, hp, wp = feats.shape
        return feats.permute(0, 2, 3, 1).contiguous(), hp, wp

    def forward(self, pixels: Tensor, *, frames: int = 1) -> Tensor:
        """Encode images or video.

        ``pixels`` is ``(B, C, H, W)`` for images, or ``(B * frames, C, H, W)``
        with ``frames > 1`` for video.  Returns ``(B, tokens, dim * shuffle^2)``
        after temporal pooling and pixel shuffle.
        """
        grid, hp, wp = self.patchify(pixels)
        bf = grid.shape[0]
        b = bf // frames
        x = grid.view(bf, hp * wp, -1)
        if frames > 1:
            x = x.view(b, frames * hp * wp, -1)

        for block in self.blocks:
            x = block(x, frames=frames)
        x = self.norm(x)

        if frames > 1:
            # Temporal pooling compresses tokens along the time dimension.
            pool = min(self.cfg.temporal_pool, frames)
            x = x.view(b, frames, hp * wp, -1)
            if pool > 1:
                keep = (frames // pool) * pool
                x = x[:, :keep].view(b, keep // pool, pool, hp * wp, -1).mean(2)
            x = x.reshape(b, -1, x.shape[-1])
            out_frames = x.shape[1] // (hp * wp)
        else:
            out_frames = 1

        # 2x2 pixel shuffle: 4x fewer visual tokens before projection.
        f = self.cfg.pixel_shuffle
        if f > 1:
            x = x.view(b * out_frames, hp, wp, -1)
            x = pixel_shuffle(x, f)
            x = x.reshape(b, -1, x.shape[-1])
        return x

    def output_dim(self) -> int:
        return self.cfg.dim * self.cfg.pixel_shuffle**2

    def n_tokens(self, height: int, width: int, frames: int = 1) -> int:
        """Visual tokens produced for an input of this size."""
        hp, wp = height // self.cfg.patch_size, width // self.cfg.patch_size
        f = self.cfg.pixel_shuffle
        per_frame = (hp // f) * (wp // f)
        pooled = max(1, frames // self.cfg.temporal_pool) if frames > 1 else 1
        return per_frame * pooled
