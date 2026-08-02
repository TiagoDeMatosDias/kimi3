"""Kimi Delta Attention module (paper section 2.1.1).

KDA is the linear-attention half of K3's hybrid: three of these for every Gated
MLA layer.  It replaces the growing key-value cache of softmax attention with a
fixed-size recurrent state ``S`` of shape ``(d_k, d_v)`` per head, which is what
makes a 1M-token context affordable -- and what KDA Context Parallelism exploits
(paper section 5.1.2).

Two changes distinguish K3's KDA from Kimi Linear's:

1. **Lower-bounded decay** (Eq. 5).  Kimi Linear maps decay logits through an
   unbounded negative-softplus, ``g = -exp(A) * softplus(z)``, whose cumulative
   product can underflow -- and whose reciprocal, needed by the chunkwise form,
   can overflow.  K3 instead uses a scaled sigmoid, ``g = g_min * sigmoid(exp(A)
   z)``, bounding the log-decay from below by ``g_min = -5``.  Every causal tile
   then fits in BF16 and can be computed with dense Tensor-Core matmuls,
   eliminating the explicit position-pair path on diagonal tiles.
2. **Full-rank output gate** (Eq. 6).  The low-rank gate of Kimi Linear becomes a
   full-rank, input-dependent projection applied after a head-wise RMSNorm.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kimi3.config import KDAConfig
from kimi3.modules.kda_ref import kda_chunkwise, kda_step, safe_chunk_size
from kimi3.modules.norm import HeadRMSNorm, l2_normalize
from kimi3.modules.short_conv import ShortConv

__all__ = ["KimiDeltaAttention", "KDACache"]


class KDACache:
    """Per-layer decoding state: the recurrent matrix plus the ShortConv windows."""

    __slots__ = ("state", "conv_q", "conv_k", "conv_v")

    def __init__(
        self,
        state: Tensor,
        conv_q: Tensor,
        conv_k: Tensor,
        conv_v: Tensor,
    ):
        self.state = state
        self.conv_q = conv_q
        self.conv_k = conv_k
        self.conv_v = conv_v


class KimiDeltaAttention(nn.Module):
    def __init__(self, dim: int, cfg: KDAConfig, *, layer_idx: int = 0, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.cfg = cfg
        self.layer_idx = layer_idx
        h, dk, dv = cfg.num_heads, cfg.head_dim_k, cfg.head_dim_v
        self.num_heads, self.head_dim_k, self.head_dim_v = h, dk, dv
        k_dim, v_dim = cfg.k_dim, cfg.v_dim

        self.q_proj = nn.Linear(dim, k_dim, bias=False)
        self.k_proj = nn.Linear(dim, k_dim, bias=False)
        self.v_proj = nn.Linear(dim, v_dim, bias=False)
        self.q_conv = ShortConv(k_dim, cfg.conv_kernel)
        self.k_conv = ShortConv(k_dim, cfg.conv_kernel)
        self.v_conv = ShortConv(v_dim, cfg.conv_kernel)

        self.beta_proj = nn.Linear(dim, h, bias=False)
        # Low-rank decay logits, Eq. 2: z = W_up W_down x + b_alpha.
        self.alpha_down = nn.Linear(dim, cfg.alpha_rank, bias=False)
        self.alpha_up = nn.Linear(cfg.alpha_rank, k_dim, bias=False)
        self.alpha_bias = nn.Parameter(torch.empty(k_dim))
        # Per-head log-scale A_h of Eq. 5; initialised to 0 as the paper states.
        self.a_log = nn.Parameter(torch.zeros(h))

        self.o_norm = HeadRMSNorm(dv, eps)
        self.g_proj = nn.Linear(dim, v_dim, bias=False)   # full-rank output gate
        self.o_proj = nn.Linear(v_dim, dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            # Zero-init the decay up-projection so the initial log-decay is exactly
            # the bias; gradients still reach it, and the down-projection follows
            # once it becomes non-zero (the LoRA convention).
            self.alpha_up.weight.zero_()
            # Solve g_min * sigmoid(z) = log(alpha_init) for z, so the retention
            # factor starts at cfg.alpha_init while respecting the exp(g_min) floor.
            target = math.log(self.cfg.alpha_init) / self.cfg.g_min
            self.alpha_bias.fill_(math.log(target / (1.0 - target)))

    # -- decay ---------------------------------------------------------------

    def log_decay(self, x: Tensor) -> Tensor:
        """Eq. 5: ``g = g_min * sigmoid(exp(A_h) z)``, bounded in ``(g_min, 0)``."""
        b, t, _ = x.shape
        z = self.alpha_up(self.alpha_down(x)) + self.alpha_bias
        z = z.view(b, t, self.num_heads, self.head_dim_k)
        scale = self.a_log.exp().view(1, 1, self.num_heads, 1)
        return self.cfg.g_min * torch.sigmoid(scale * z)

    # -- projections ---------------------------------------------------------

    def _project(
        self, x: Tensor, cache: KDACache | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, tuple[Tensor, Tensor, Tensor]]:
        b, t, _ = x.shape
        cq = cache.conv_q if cache else None
        ck = cache.conv_k if cache else None
        cv = cache.conv_v if cache else None
        q, cq = self.q_conv(self.q_proj(x), cq)
        k, ck = self.k_conv(self.k_proj(x), ck)
        v, cv = self.v_conv(self.v_proj(x), cv)
        # Swish (SiLU) then L2 normalisation on the query/key pair (Eq. 2).
        q = l2_normalize(F.silu(q).view(b, t, self.num_heads, self.head_dim_k))
        k = l2_normalize(F.silu(k).view(b, t, self.num_heads, self.head_dim_k))
        v = F.silu(v).view(b, t, self.num_heads, self.head_dim_v)
        beta = torch.sigmoid(self.beta_proj(x))                 # (b, t, h)
        g = self.log_decay(x)                                   # (b, t, h, dk)
        return q, k, v, beta, g, (cq, ck, cv)

    # -- forward -------------------------------------------------------------

    def effective_chunk_size(self, dtype: torch.dtype) -> int:
        """Chunk width that keeps ``1 / gamma`` inside ``dtype``'s range.

        At ``g_min = -5`` this is the paper's 16-token tile for both float32 and
        bfloat16.  The configured ``chunk_size`` is the *outer* schedule used by
        the fused kernel; the PyTorch path uses the tile directly, which is
        numerically identical.
        """
        safe = safe_chunk_size(self.cfg.g_min, dtype)
        return max(1, min(self.cfg.chunk_size, safe))

    def forward(
        self,
        x: Tensor,
        *,
        reset_mask: Tensor | None = None,
        cache: KDACache | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """``x`` is ``(batch, seq, dim)``.  Returns ``(output, final_state)``."""
        b, t, _ = x.shape
        q, k, v, beta, g, conv_states = self._project(x, cache)

        # (b, t, h, d) -> (b, h, t, d) for the recurrence.
        qh, kh, vh = (z.transpose(1, 2) for z in (q, k, v))
        gh = g.transpose(1, 2)
        bh = beta.transpose(1, 2)

        state_in = initial_state if initial_state is not None else (cache.state if cache else None)
        work_dtype = torch.float32 if x.dtype != torch.float64 else torch.float64
        chunk = self.effective_chunk_size(work_dtype)

        if t == 1 and state_in is not None:
            out, state = kda_step(
                qh[:, :, 0].to(work_dtype),
                kh[:, :, 0].to(work_dtype),
                vh[:, :, 0].to(work_dtype),
                gh[:, :, 0].to(work_dtype),
                bh[:, :, 0].to(work_dtype),
                state_in.to(work_dtype),
            )
            out = out.unsqueeze(2)
        else:
            fn = self._kernel()
            out, state = fn(
                qh,
                kh,
                vh,
                gh,
                bh,
                chunk_size=chunk,
                initial_state=state_in,
                reset_mask=reset_mask,
                dtype=work_dtype,
            )

        # Eq. 6: head-wise RMSNorm, then the full-rank input-dependent gate.
        out = out.transpose(1, 2).reshape(b, t, self.num_heads, self.head_dim_v)
        out = self.o_norm(out.to(x.dtype)).reshape(b, t, -1)
        out = out * torch.sigmoid(self.g_proj(x))
        out = self.o_proj(out)

        if cache is not None:
            cache.state = state
            cache.conv_q, cache.conv_k, cache.conv_v = conv_states
        return out, state

    def _kernel(self):
        """Pick the fused Triton kernel when it is available and applicable."""
        if self.cfg.use_triton:
            try:
                from kimi3.modules.kda_triton import kda_chunkwise_triton, triton_available

                if triton_available():
                    return kda_chunkwise_triton
            except Exception:  # pragma: no cover - fallback path
                pass
        return kda_chunkwise

    # -- decoding ------------------------------------------------------------

    def init_cache(self, batch: int, *, device=None, dtype=torch.float32) -> KDACache:
        pad = self.cfg.conv_kernel - 1
        return KDACache(
            state=torch.zeros(
                batch, self.num_heads, self.head_dim_k, self.head_dim_v,
                device=device, dtype=dtype,
            ),
            conv_q=torch.zeros(batch, self.cfg.k_dim, pad, device=device, dtype=dtype),
            conv_k=torch.zeros(batch, self.cfg.k_dim, pad, device=device, dtype=dtype),
            conv_v=torch.zeros(batch, self.cfg.v_dim, pad, device=device, dtype=dtype),
        )

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.num_heads}, "
            f"head_dim_k={self.head_dim_k}, head_dim_v={self.head_dim_v}, "
            f"g_min={self.cfg.g_min}"
        )
