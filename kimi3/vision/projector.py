"""Lightweight MLP projector into the LLM embedding space (paper section 2.4)."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from kimi3.config import ViTConfig
from kimi3.modules.norm import RMSNorm

__all__ = ["VisionProjector"]


class VisionProjector(nn.Module):
    """Maps pixel-shuffled ViT features to the backbone's token embeddings.

    Deliberately small: the paper's design puts capacity in the tower and the
    backbone, not in the adapter between them, because the backbone is trained
    jointly on visual tokens from step one and does not need an adapter to
    translate for it.
    """

    def __init__(self, vit_cfg: ViTConfig, model_dim: int, eps: float = 1e-6):
        super().__init__()
        in_dim = vit_cfg.dim * vit_cfg.pixel_shuffle**2
        hidden = vit_cfg.projector_hidden or model_dim
        self.norm = RMSNorm(in_dim, eps)
        self.fc1 = nn.Linear(in_dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, model_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))
