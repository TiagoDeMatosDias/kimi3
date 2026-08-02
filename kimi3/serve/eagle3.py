r"""EAGLE-3 draft model for speculative decoding (paper section 4.1.4).

K3 is pre-trained with a multi-token-prediction layer that mirrors the structure
of a backbone block.  That layer is the starting point for the draft model: it is
fine-tuned into an EAGLE-3-style single decoder layer, with the target model
frozen and only the draft layer and its feature-fusion projection trained.

Two details matter.

**Feature fusion.**  The draft input fuses low-, mid-, and high-level features of
the target model, taken from the outputs of the 1st, 4th, and final Attention
Residual blocks.  They are concatenated and projected to the hidden size by a
bias-free matrix ``W_E3`` initialised as ``[0 0 I]``, so at initialisation the
fused representation coincides exactly with the high-level feature ``h_h`` -- the
input the MTP layer was pre-trained on -- and the model *gradually learns* to
incorporate the lower and mid-level features rather than being perturbed at step
zero.

**The loss.**  Speculative decoding's speedup is governed by the per-token
acceptance rate ``sum_x min(p(x), q(x))`` under lossless speculative sampling,
where ``p`` and ``q`` are the target and draft next-token distributions.
Minimising the conventional KL surrogate does *not* guarantee maximising that
rate for a capacity-limited draft model, so K3 optimises the likelihood-based LK
loss directly:

    L_LK = -log sum_x min(p(x), q(x))

evaluated at temperature 1 with no auxiliary ground-truth cross-entropy term.

Training unrolls the draft for seven steps: beyond the first, where the
target-side features of the newest position are unavailable, the draft consumes
its own outputs from earlier steps, mirroring the recurrent drafting procedure at
inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["Eagle3Draft", "lk_loss", "acceptance_rate", "FeatureFusion"]


def acceptance_rate(p: Tensor, q: Tensor) -> Tensor:
    """``sum_x min(p(x), q(x))`` -- the quantity speculative decoding's speedup
    is proportional to."""
    return torch.minimum(p, q).sum(-1)


def lk_loss(target_logits: Tensor, draft_logits: Tensor) -> Tensor:
    """Eq. 16, at temperature 1.

    Directly the negative log acceptance rate, with no ground-truth
    cross-entropy term -- optimising the thing that actually determines the
    speedup instead of a surrogate for it.
    """
    p = torch.softmax(target_logits.float(), dim=-1)
    q = torch.softmax(draft_logits.float(), dim=-1)
    return -torch.log(acceptance_rate(p, q).clamp_min(1e-9)).mean()


class FeatureFusion(nn.Module):
    """Bias-free ``W_E3``, initialised ``[0 0 I]``."""

    def __init__(self, dim: int, n_sources: int = 3):
        super().__init__()
        self.dim = dim
        self.n_sources = n_sources
        self.proj = nn.Linear(dim * n_sources, dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.proj.weight.zero_()
            # [0 ... 0 I]: the last source (the high-level feature) passes through.
            self.proj.weight[:, -self.dim:] = torch.eye(self.dim)

    def forward(self, features: list[Tensor]) -> Tensor:
        if len(features) != self.n_sources:
            raise ValueError(f"expected {self.n_sources} feature sources")
        return self.proj(torch.cat(features, dim=-1))


@dataclass
class DraftConfig:
    #: Training-time unroll length (the paper's test protocol).
    unroll_steps: int = 7
    #: AttnRes blocks the fused features are taken from.
    feature_blocks: tuple[int, int, int] = (0, 3, -1)
    #: MoE expert weights in MXFP4 with MXFP8 input activations (section 4.1.4).
    qat: bool = True


class Eagle3Draft(nn.Module):
    """Draft model fine-tuned from the pre-trained MTP layer."""

    def __init__(self, mtp_layer: nn.Module, dim: int, lm_head: nn.Module,
                 cfg: DraftConfig | None = None):
        super().__init__()
        self.cfg = cfg or DraftConfig()
        self.fusion = FeatureFusion(dim, n_sources=len(self.cfg.feature_blocks))
        self.layer = mtp_layer
        self.lm_head = lm_head

    def fuse(self, block_features: list[Tensor]) -> Tensor:
        picked = [block_features[i] for i in self.cfg.feature_blocks]
        return self.fusion(picked)

    def forward(self, fused: Tensor, next_embeds: Tensor) -> Tensor:
        h = self.layer(fused, next_embeds)
        return self.lm_head(h)

    @torch.no_grad()
    def draft(
        self, fused: Tensor, embed_fn, *, n_steps: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Autoregressive drafting: after the first step the draft consumes its
        own outputs, exactly as at inference."""
        n_steps = n_steps or self.cfg.unroll_steps
        tokens, logits_out = [], []
        state = fused
        last = embed_fn(torch.zeros(fused.shape[:2], dtype=torch.long, device=fused.device))
        for _ in range(n_steps):
            logits = self.forward(state, last)
            nxt = logits[:, -1:].argmax(-1)
            tokens.append(nxt)
            logits_out.append(logits[:, -1:])
            last = embed_fn(nxt)
            state = state[:, -1:]
        return torch.cat(tokens, dim=1), torch.cat(logits_out, dim=1)


def speedup_from_acceptance(rate: float, draft_len: int) -> float:
    """Expected tokens per target forward under lossless speculative sampling."""
    if rate >= 1.0:
        return float(draft_len + 1)
    return (1.0 - rate ** (draft_len + 1)) / (1.0 - rate)
