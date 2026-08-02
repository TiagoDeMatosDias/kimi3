"""Core architectural modules of Kimi K3."""

from kimi3.modules.attn_res import AttentionResiduals, AttnResState
from kimi3.modules.kda import KimiDeltaAttention
from kimi3.modules.mla import GatedMLA
from kimi3.modules.moe import DenseFFN, StableLatentMoE
from kimi3.modules.norm import RMSNorm, l2_normalize
from kimi3.modules.router_qb import QuantileBalancingRouter
from kimi3.modules.short_conv import ShortConv
from kimi3.modules.situ_glu import SiTUGLU, situ_glu

__all__ = [
    "AttentionResiduals",
    "AttnResState",
    "DenseFFN",
    "GatedMLA",
    "KimiDeltaAttention",
    "QuantileBalancingRouter",
    "RMSNorm",
    "ShortConv",
    "SiTUGLU",
    "StableLatentMoE",
    "l2_normalize",
    "situ_glu",
]
