"""Gated Multi-head Latent Attention (paper section 2.1.2).

MLA compresses each token's key-value representation into a low-dimensional
latent ``c = W_c x`` and reconstructs the per-head keys and values through learned
up-projections at attention time, so only ``c`` is cached.

K3 makes two changes to the DeepSeek-V2 formulation it inherits:

* **No Position Encoding.**  Every MLA layer is NoPE -- there is no RoPE applied
  to queries or keys and therefore no decoupled rope head dimension.  Positional
  information reaches these layers entirely through the interleaved KDA layers,
  whose recurrent gating and decay are inherently position- and recency-aware.
  The practical consequence is that extending the context to 1M requires no
  positional-parameter surgery at all: no frequency-base retuning, no YaRN.
* **A full-rank output gate** (Eq. 7): ``y = W_o[sigmoid(W_g x) * o]``, letting
  each token modulate which channels it reads from global attention.

During training the attention output is accumulated in FP32 to correct the biased
rounding error of flash attention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kimi3.config import MLAConfig
from kimi3.modules.norm import RMSNorm

__all__ = ["GatedMLA", "MLACache"]


class MLACache:
    """Decoding cache.  Only the compressed latent is stored, which is the whole
    point of MLA: the cache grows with ``kv_lora_rank`` rather than
    ``num_heads * head_dim``."""

    __slots__ = ("kv_latent", "length")

    def __init__(self, kv_latent: Tensor, length: int = 0):
        self.kv_latent = kv_latent
        self.length = length

    def append(self, latent: Tensor) -> Tensor:
        """Append ``(batch, new, rank)`` and return the full latent history."""
        self.kv_latent = (
            latent if self.kv_latent is None else torch.cat([self.kv_latent, latent], dim=1)
        )
        self.length = self.kv_latent.shape[1]
        return self.kv_latent


class GatedMLA(nn.Module):
    def __init__(self, dim: int, cfg: MLAConfig, *, layer_idx: int = 0, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.cfg = cfg
        self.layer_idx = layer_idx
        h = cfg.num_heads
        self.num_heads = h
        self.qk_head_dim = cfg.qk_head_dim
        self.v_head_dim = cfg.v_head_dim
        self.scale = cfg.qk_head_dim**-0.5

        if cfg.q_lora_rank is None:
            self.q_proj = nn.Linear(dim, cfg.qk_dim, bias=False)
            self.q_down = self.q_up = self.q_norm = None
        else:
            self.q_proj = None
            self.q_down = nn.Linear(dim, cfg.q_lora_rank, bias=False)
            self.q_norm = RMSNorm(cfg.q_lora_rank, eps)
            self.q_up = nn.Linear(cfg.q_lora_rank, cfg.qk_dim, bias=False)

        self.kv_down = nn.Linear(dim, cfg.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, eps)
        self.k_up = nn.Linear(cfg.kv_lora_rank, cfg.qk_dim, bias=False)
        self.v_up = nn.Linear(cfg.kv_lora_rank, cfg.v_dim, bias=False)

        self.g_proj = nn.Linear(dim, cfg.v_dim, bias=False)   # full-rank gate, Eq. 7
        self.o_proj = nn.Linear(cfg.v_dim, dim, bias=False)

    def _queries(self, x: Tensor) -> Tensor:
        if self.q_proj is not None:
            return self.q_proj(x)
        assert self.q_down is not None and self.q_norm is not None and self.q_up is not None
        return self.q_up(self.q_norm(self.q_down(x)))

    def forward(
        self,
        x: Tensor,
        *,
        attn_mask: Tensor | None = None,
        cache: MLACache | None = None,
    ) -> Tensor:
        b, t, _ = x.shape
        h, dqk, dv = self.num_heads, self.qk_head_dim, self.v_head_dim

        q = self._queries(x).view(b, t, h, dqk).transpose(1, 2)

        latent = self.kv_norm(self.kv_down(x))
        if cache is not None:
            latent = cache.append(latent)
        kv_len = latent.shape[1]

        k = self.k_up(latent).view(b, kv_len, h, dqk).transpose(1, 2)
        v = self.v_up(latent).view(b, kv_len, h, dv).transpose(1, 2)

        if self.cfg.attn_out_fp32 and self.training:
            q, k, v = q.float(), k.float(), v.float()

        is_causal = attn_mask is None and kv_len == t
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=self.scale
        )
        out = out.transpose(1, 2).reshape(b, t, h * dv).to(x.dtype)

        # Eq. 7: input-dependent, channel-wise, full-rank output gate.
        out = out * torch.sigmoid(self.g_proj(x))
        return self.o_proj(out)

    def init_cache(self, batch: int, *, device=None, dtype=torch.float32) -> MLACache:
        return MLACache(
            torch.zeros(batch, 0, self.cfg.kv_lora_rank, device=device, dtype=dtype)
        )

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.num_heads}, qk={self.qk_head_dim}, "
            f"v={self.v_head_dim}, q_lora={self.cfg.q_lora_rank}, "
            f"kv_lora={self.cfg.kv_lora_rank}, nope=True"
        )
