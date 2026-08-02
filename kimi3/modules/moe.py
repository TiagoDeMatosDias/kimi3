r"""Stable LatentMoE (paper section 2.3, Eq. 11).

Expanding both the expert pool and the number of active experts widens the space
of specialisations, but in a conventional MoE every selected expert receives the
full ``d``-dimensional token, so communication and expert-weight traffic scale
with the routing multiplicity.  LatentMoE separates the widths: shared experts
keep a full-width path for common transformations, while routed experts operate
in a compact latent space of width ``l``::

    u = sum_{i in T_k(x)} p_i E_i^routed(W_down x)         W_down: d -> l
    y = sum_j E_j^shared(x) + W_up RMSNorm(u)              W_up:   l -> d

That is what lets K3 run 896 routed experts with 16 active per token -- a sparsity
of 56 -- at a tractable cost.

This extreme sparsity amplifies two failure modes of the vanilla design, and
"Stable" LatentMoE names the three fixes:

1. The routed path composes ``W_down``, a gated multi-branch expert FFN, and
   ``W_up`` into a chain of nearly four consecutive matrix multiplications.  At
   2.8T that ill-conditioned chain explodes.  **An RMSNorm before the
   up-projection** (section 2.3.1) removes the sensitivity of the routed branch's
   scale to which experts were selected and how they were weighted, before it is
   combined with the full-width shared branch.  It is not optional, and it also
   improves validation loss on its own.
2. Both factors of SwiGLU are unbounded, so coincident large coordinates produce
   activation outliers.  **SiTU-GLU** (section 2.3.2) caps them smoothly.
3. Balancing nearly ``10^3`` experts exceeds the regime where fixed-step loss-free
   bias updates behave.  **Quantile Balancing** (section 2.3.3) solves for the
   bias directly.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from kimi3.config import MoEConfig
from kimi3.modules.norm import RMSNorm
from kimi3.modules.router_qb import QuantileBalancingRouter, RouterOutput
from kimi3.modules.situ_glu import SiTUGLU

__all__ = ["StableLatentMoE", "DenseFFN", "MoEOutput"]


class MoEOutput:
    __slots__ = ("hidden", "router")

    def __init__(self, hidden: Tensor, router: RouterOutput | None):
        self.hidden = hidden
        self.router = router


class DenseFFN(nn.Module):
    """Full-width SiTU-GLU feed-forward, used by the leading dense layer."""

    def __init__(self, dim: int, hidden: int, cfg: MoEConfig):
        super().__init__()
        self.ffn = SiTUGLU(
            dim, hidden, beta_gate=cfg.situ_beta_gate, beta_up=cfg.situ_beta_up
        )

    def forward(self, x: Tensor) -> MoEOutput:
        return MoEOutput(self.ffn(x), None)


class GroupedExperts(nn.Module):
    """``n`` SiTU-GLU experts stored as batched weights.

    Keeping the experts as three stacked tensors rather than ``n`` modules is what
    lets dispatch become a grouped GEMM -- the shape MoonEP schedules in phase 5.
    """

    def __init__(
        self,
        n_experts: int,
        dim_in: int,
        hidden: int,
        dim_out: int,
        *,
        beta_gate: float,
        beta_up: float,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.dim_in, self.hidden, self.dim_out = dim_in, hidden, dim_out
        self.beta_gate, self.beta_up = beta_gate, beta_up
        self.gate = nn.Parameter(torch.empty(n_experts, dim_in, hidden))
        self.up = nn.Parameter(torch.empty(n_experts, dim_in, hidden))
        self.down = nn.Parameter(torch.empty(n_experts, hidden, dim_out))
        #: Quantisation-aware training (paper section 4.1.4).  When enabled the
        #: forward pass sees MXFP4 expert weights and MXFP8 activations while the
        #: master weights stay in higher precision, so the model adapts to the
        #: deployment numerics instead of meeting them for the first time at
        #: export.  Off by default; ``kimi3.quant.mxfp.apply_qat`` turns it on.
        self.qat_enabled = False
        self.reset_parameters()

    def _q_weight(self, w: Tensor) -> Tensor:
        if not self.qat_enabled:
            return w
        from kimi3.quant.mxfp import fake_quant, mxfp4_quantize

        return fake_quant(w, mxfp4_quantize)

    def _q_act(self, x: Tensor) -> Tensor:
        if not self.qat_enabled:
            return x
        from kimi3.quant.mxfp import fake_quant, mxfp8_quantize

        return fake_quant(x, mxfp8_quantize)

    def reset_parameters(self) -> None:
        for w, fan_in in ((self.gate, self.dim_in), (self.up, self.dim_in), (self.down, self.hidden)):
            nn.init.normal_(w, std=fan_in**-0.5)

    def forward_indexed(self, x: Tensor, expert_ids: Tensor) -> Tensor:
        """Apply expert ``expert_ids[t]`` to row ``t`` of ``x``.

        Rows are permuted into expert-contiguous order so each expert's work is a
        single dense matmul, then permuted back once.  This is the shape MoonEP
        turns into a grouped GEMM with a fused permute/unpermute in phase 5; here
        the permutation is a plain gather and the inverse a single scatter.
        """
        from kimi3.modules.situ_glu import situ_glu

        order = torch.argsort(expert_ids)
        counts = torch.bincount(expert_ids, minlength=self.n_experts)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        x_sorted = x.index_select(0, order)

        pieces = []
        for e in range(self.n_experts):
            lo, hi = int(offsets[e]), int(offsets[e + 1])
            if lo == hi:
                continue
            xe = self._q_act(x_sorted[lo:hi])
            h = situ_glu(
                xe @ self._q_weight(self.gate[e]),
                xe @ self._q_weight(self.up[e]),
                self.beta_gate,
                self.beta_up,
            )
            pieces.append(self._q_act(h) @ self._q_weight(self.down[e]))

        if not pieces:
            return x.new_zeros(x.shape[0], self.dim_out)
        sorted_out = torch.cat(pieces, dim=0)
        out = torch.empty(
            x.shape[0], self.dim_out, dtype=sorted_out.dtype, device=x.device
        )
        return out.index_copy_(0, order, sorted_out)

    def forward_all(self, x: Tensor) -> Tensor:
        """Apply every expert to every row: ``(n, tokens, dim_out)``.

        Only used by tiny configs and by tests; the dispatch path is the norm.
        """
        from kimi3.modules.situ_glu import situ_glu

        xq = self._q_act(x)
        h = situ_glu(
            torch.einsum("td,ndh->nth", xq, self._q_weight(self.gate)),
            torch.einsum("td,ndh->nth", xq, self._q_weight(self.up)),
            self.beta_gate,
            self.beta_up,
        )
        return torch.einsum("nth,nho->nto", self._q_act(h), self._q_weight(self.down))


class StableLatentMoE(nn.Module):
    def __init__(self, dim: int, cfg: MoEConfig, *, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.cfg = cfg
        ell = cfg.latent_dim

        self.down_proj = nn.Linear(dim, ell, bias=False)     # W_down: d -> l
        self.up_proj = nn.Linear(ell, dim, bias=False)       # W_up:   l -> d
        # The stabiliser of section 2.3.1, between aggregation and up-projection.
        self.latent_norm = RMSNorm(ell, eps) if cfg.rmsnorm_before_up else nn.Identity()

        self.router = QuantileBalancingRouter(
            dim,
            cfg.n_routed,
            cfg.top_k,
            enabled=cfg.qb_enabled,
            bins=cfg.qb_bins,
            ema=cfg.qb_ema,
        )
        self.experts = GroupedExperts(
            cfg.n_routed,
            ell,
            cfg.expert_hidden,
            ell,
            beta_gate=cfg.situ_beta_gate,
            beta_up=cfg.situ_beta_up,
        )
        self.shared = nn.ModuleList(
            SiTUGLU(
                dim,
                cfg.shared_hidden,
                beta_gate=cfg.situ_beta_gate,
                beta_up=cfg.situ_beta_up,
            )
            for _ in range(cfg.n_shared)
        )

    def forward(self, x: Tensor) -> MoEOutput:
        b, t, d = x.shape
        flat = x.reshape(-1, d)

        route = self.router(flat)
        latent = self.down_proj(flat)                              # (tokens, l)

        k = self.cfg.top_k
        rows = torch.arange(flat.shape[0], device=x.device).repeat_interleave(k)
        expert_ids = route.indices.reshape(-1)
        weights = route.weights.reshape(-1, 1)

        expert_out = self.experts.forward_indexed(latent[rows], expert_ids)
        u = torch.zeros_like(latent)
        u.index_add_(0, rows, (expert_out * weights).to(u.dtype))

        y = self.up_proj(self.latent_norm(u))
        for expert in self.shared:
            y = y + expert(flat)
        return MoEOutput(y.view(b, t, d), route)

    def extra_repr(self) -> str:
        c = self.cfg
        return (
            f"dim={self.dim}, latent={c.latent_dim}, routed={c.n_routed}, "
            f"shared={c.n_shared}, top_k={c.top_k}, sparsity={c.n_routed / c.top_k:.0f}"
        )
