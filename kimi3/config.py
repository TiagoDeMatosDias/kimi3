"""Configuration dataclasses, validation, and the analytic parameter counter.

Everything here is symbolic: the counter walks a config and computes parameter,
FLOP, and memory figures without allocating a single tensor.  That is what makes
the paper's 2.8T configuration auditable on a 4GB laptop GPU.

Paper references are to arXiv:2607.24653v1 (Kimi K3: Open Frontier Intelligence).
Table 1 is the architectural comparison between K2 and K3.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Literal

__all__ = [
    "KDAConfig",
    "MLAConfig",
    "MoEConfig",
    "AttnResConfig",
    "MTPConfig",
    "ViTConfig",
    "ModelConfig",
    "OptimConfig",
    "DataConfig",
    "ParallelConfig",
    "TrainConfig",
    "Kimi3Config",
    "ParamCount",
    "count_params",
    "count_vit_params",
    "flops_per_token",
    "estimate_memory",
    "load_config",
    "save_config",
]

LayerKind = Literal["kda", "mla"]

# ---------------------------------------------------------------------------
# Component configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KDAConfig:
    """Kimi Delta Attention (paper section 2.1.1).

    ``alpha_rank`` is the rank of the low-rank decay projection ``W_alpha_up @
    W_alpha_down`` from Eq. 2.  Table 1 does not specify it; 512 is chosen because
    it makes :func:`count_params` reproduce the paper's 2.78T / 104.2B headline
    figures to within 0.1% (see docs/AMBIGUITIES.md).
    """

    num_heads: int = 96
    head_dim_k: int = 128
    head_dim_v: int = 128
    alpha_rank: int = 512
    conv_kernel: int = 4
    chunk_size: int = 64
    tile_size: int = 16
    #: Lower bound on the log-decay (Eq. 5).  Fixed at -5 by the paper.
    g_min: float = -5.0
    #: Target retention factor at initialisation; sets ``b_alpha`` (Mamba-2/GDN
    #: convention).  With ``g_min = -5`` the floor is ``alpha >= exp(-5)``.
    alpha_init: float = 0.99
    #: Use the fused Triton kernel when available (falls back silently).
    use_triton: bool = True

    @property
    def k_dim(self) -> int:
        return self.num_heads * self.head_dim_k

    @property
    def v_dim(self) -> int:
        return self.num_heads * self.head_dim_v


@dataclass(frozen=True)
class MLAConfig:
    """Gated Multi-head Latent Attention (paper section 2.1.2).

    NoPE throughout: there are no RoPE dimensions, no frequency base, and nothing
    to retune when the context window is extended (paper section 3.4).
    """

    num_heads: int = 96
    qk_head_dim: int = 128
    v_head_dim: int = 128
    #: DeepSeek-V2/V3 MLA ranks.  ``None`` disables the low-rank query path.
    q_lora_rank: int | None = 1536
    kv_lora_rank: int = 512
    #: Keep the attention output in FP32 during training to correct the biased
    #: rounding error of flash attention (paper section 2.1.2, ref [98]).
    attn_out_fp32: bool = True

    @property
    def qk_dim(self) -> int:
        return self.num_heads * self.qk_head_dim

    @property
    def v_dim(self) -> int:
        return self.num_heads * self.v_head_dim


@dataclass(frozen=True)
class MoEConfig:
    """Stable LatentMoE (paper section 2.3).

    Routed experts live in a compact latent space of width ``latent_dim`` while
    shared experts keep a full-width path (Eq. 11).  ``rmsnorm_before_up`` is the
    "Normalized LatentMoE" fix of section 2.3.1. It is required at scale.
    """

    n_routed: int = 896
    n_shared: int = 2
    top_k: int = 16
    latent_dim: int = 3584
    expert_hidden: int = 3072
    shared_hidden: int = 3072
    #: SiTU-GLU soft caps (Eq. 12): gate branch and up branch respectively.
    situ_beta_gate: float = 4.0
    situ_beta_up: float = 25.0
    rmsnorm_before_up: bool = True
    # --- Quantile Balancing (section 2.3.3, appendices C and D) ---
    qb_enabled: bool = True
    #: Number of histogram bins for the quantile estimator (appendix D uses 1000).
    qb_bins: int = 1000
    #: Optional EMA over estimated quantiles; 0 disables (appendix D refinement).
    qb_ema: float = 0.0


@dataclass(frozen=True)
class AttnResConfig:
    """Block Attention Residuals (paper section 2.2, Eqs. 8-10).

    For K3 the paper partitions 93 layers into 8 blocks of 12 (final block
    partial), giving 9 sources once the embedding is counted.  Figure 2 draws a
    residual arrow per *module*, so reads and writes happen at sublayer
    granularity while the block partition counts decoder layers.
    """

    enabled: bool = True
    #: Block size measured in decoder layers.
    block_size: int = 12
    granularity: Literal["sublayer", "layer"] = "sublayer"
    #: Full O(L^2 d) form; only used as a test oracle / for tiny models.
    full: bool = False


@dataclass(frozen=True)
class MTPConfig:
    """Multi-token prediction head (paper sections 4.1.4 and Table 1)."""

    enabled: bool = True
    n_layers: int = 1
    #: Attention flavour of the MTP block; it mirrors a backbone block.
    layer_kind: LayerKind = "mla"
    loss_weight: float = 0.3


@dataclass(frozen=True)
class ViTConfig:
    """MoonViT-V2 (paper section 2.4).

    Trained from scratch under next-token prediction: no SigLIP initialisation
    and no contrastive objective.  RMSNorm everywhere and *all* bias terms are
    removed from linear and attention projections, which is the stability recipe
    that makes from-scratch training work (Figure 6).
    """

    enabled: bool = True
    n_layers: int = 27
    dim: int = 1152
    num_heads: int = 12
    patch_size: int = 14
    #: Solved so the counter lands on the paper's 401M (docs/AMBIGUITIES.md).
    mlp_hidden: int = 4128
    mlp_glu: bool = False
    in_channels: int = 3
    #: 2x2 pixel shuffle before projection: 4x fewer visual tokens.
    pixel_shuffle: int = 2
    #: Factorised attention: intra-frame spatial then inter-frame temporal.
    factorized_attention: bool = True
    temporal_pool: int = 2
    max_image_size: int = 3584
    #: Projector hidden width; ``None`` means ``model.dim``.
    projector_hidden: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    """Backbone shape.  Defaults are the paper's 2.8T configuration (Table 1)."""

    dim: int = 7168
    n_layers: int = 93
    vocab_size: int = 160_000
    #: Three KDA layers per Gated MLA layer (paper section 2.1).
    hybrid_ratio: int = 3
    #: An extra Gated MLA layer at the end, so the final layer is always global.
    trailing_global: bool = True
    #: Leading layers that use a dense FFN instead of LatentMoE (Table 1: 1).
    n_dense_layers: int = 1
    dense_ffn_hidden: int = 18_432
    tie_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    init_std: float = 0.02
    kda: KDAConfig = field(default_factory=KDAConfig)
    mla: MLAConfig = field(default_factory=MLAConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    attn_res: AttnResConfig = field(default_factory=AttnResConfig)
    mtp: MTPConfig = field(default_factory=MTPConfig)
    vit: ViTConfig = field(default_factory=ViTConfig)

    # -- derived -------------------------------------------------------------

    def layer_schedule(self) -> list[LayerKind]:
        """Return the per-layer attention kind, e.g. ``[kda, kda, kda, mla, ...]``."""
        body = self.n_layers - (1 if self.trailing_global else 0)
        period = self.hybrid_ratio + 1
        schedule: list[LayerKind] = []
        for i in range(body):
            schedule.append("mla" if (i + 1) % period == 0 else "kda")
        if self.trailing_global:
            schedule.append("mla")
        return schedule

    @property
    def n_kda_layers(self) -> int:
        return sum(1 for k in self.layer_schedule() if k == "kda")

    @property
    def n_mla_layers(self) -> int:
        return sum(1 for k in self.layer_schedule() if k == "mla")

    @property
    def n_moe_layers(self) -> int:
        return self.n_layers - self.n_dense_layers

    @property
    def n_attnres_blocks(self) -> int:
        """Number of stored block representations, excluding the embedding source."""
        return math.ceil(self.n_layers / self.attn_res.block_size)

    @property
    def n_sublayers(self) -> int:
        return 2 * self.n_layers


@dataclass(frozen=True)
class OptimConfig:
    """Per-Head Muon plus AdamW fallback (paper sections 2.5 and 3.3)."""

    lr: float = 1e-3
    #: Separate (usually smaller) learning rate for AdamW-governed tensors.
    adamw_lr: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    newton_schulz_steps: int = 5
    #: Orthogonalise each attention head's block separately (paper section 2.5).
    per_head: bool = True
    #: Kimi K2 weight clipping (qk-clip style); 0 disables.
    weight_clip: float = 0.0
    grad_clip: float = 1.0
    #: Cosine decay with 1% linear warmup (paper section 3.3).
    schedule: Literal["cosine", "wsd"] = "cosine"
    warmup_ratio: float = 0.01
    min_lr_ratio: float = 0.1


@dataclass(frozen=True)
class DataConfig:
    tokenizer: Literal["bytes", "hf"] = "bytes"
    tokenizer_path: str | None = None
    seq_len: int = 2048
    micro_batch_size: int = 1
    grad_accum: int = 1
    #: Isolate documents inside a packed sequence (KDA state resets on boundary).
    document_isolation: bool = True
    sources: tuple[str, ...] = ()
    vision_fraction: float = 0.0
    seed: int = 0


@dataclass(frozen=True)
class ParallelConfig:
    """Parallelism degrees.  ``dp`` is inferred from world size when 0."""

    dp: int = 0
    pp: int = 1
    ep: int = 1
    cp: int = 1
    tp: int = 1
    virtual_pipeline_stages: int = 1
    zero_stage: int = 1
    #: Pipeline ZeRO-2: shard gradients and keep the shards in CPU memory.
    pipeline_zero2: bool = False
    offload_grads_to_cpu: bool = False
    #: Per-tensor activation policies handled by the activation manager.
    activation_policy: Literal["none", "recompute", "fp8", "offload"] = "recompute"
    fp8_block_size: int = 128
    #: P2P-based Newton-Schulz orthogonalisation (paper section 5.2.2).
    muon_p2p: bool = False
    #: MoonEP dynamic redundant experts, capped at E/R per rank (appendix E).
    moonep: bool = False


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    log_every: int = 10
    eval_every: int = 0
    save_every: int = 0
    out_dir: str = "runs/default"
    dtype: Literal["float32", "bfloat16", "float16"] = "bfloat16"
    device: str = "auto"
    gradient_checkpointing: bool = True
    compile: bool = False
    #: Context-length curriculum in tokens (paper section 3.4):
    #: 8K -> 64K in pre-training, 256K -> 1M during cooldown.
    curriculum: tuple[int, ...] = (8192, 65536, 262144, 1048576)
    curriculum_step_fractions: tuple[float, ...] = (0.6, 0.85, 0.95, 1.0)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)


@dataclass(frozen=True)
class Kimi3Config:
    name: str = "k3"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        validate(self)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class ConfigError(ValueError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def validate(cfg: Kimi3Config) -> None:
    """Enforce the paper's structural invariants."""
    m = cfg.model
    period = m.hybrid_ratio + 1
    body = m.n_layers - (1 if m.trailing_global else 0)

    _check(m.dim > 0 and m.n_layers > 0, "dim and n_layers must be positive")
    _check(
        body % period == 0,
        f"layer count {m.n_layers} is not a whole number of "
        f"{m.hybrid_ratio}:1 blocks (+{int(m.trailing_global)} trailing global); "
        f"body {body} is not divisible by {period}",
    )
    _check(
        m.n_dense_layers < m.n_layers,
        "n_dense_layers must leave at least one MoE layer",
    )

    kda, mla, moe = m.kda, m.mla, m.moe
    _check(kda.chunk_size % kda.tile_size == 0, "chunk_size must be a multiple of tile_size")
    _check(kda.g_min < 0, "g_min must be negative (Eq. 5 bounds the log-decay from below)")
    _check(0 < kda.alpha_init < 1, "alpha_init must lie in (0, 1)")
    _check(
        math.exp(kda.g_min) < kda.alpha_init,
        "alpha_init must be above the decay floor exp(g_min)",
    )
    _check(0 < kda.alpha_rank <= kda.k_dim, "alpha_rank must be a low rank of the key dim")

    _check(mla.kv_lora_rank > 0, "kv_lora_rank must be positive")
    _check(
        mla.q_lora_rank is None or mla.q_lora_rank > 0,
        "q_lora_rank must be positive or None",
    )

    _check(0 < moe.top_k <= moe.n_routed, "top_k must lie in (0, n_routed]")
    _check(moe.n_shared >= 0, "n_shared must be non-negative")
    _check(moe.latent_dim > 0 and moe.expert_hidden > 0, "MoE widths must be positive")
    _check(moe.qb_bins >= 16, "qb_bins must be at least 16 for a usable quantile estimate")
    _check(0.0 <= moe.qb_ema < 1.0, "qb_ema must lie in [0, 1)")
    _check(moe.situ_beta_gate > 0 and moe.situ_beta_up > 0, "SiTU-GLU caps must be positive")

    ar = m.attn_res
    if ar.enabled:
        _check(ar.block_size > 0, "attn_res.block_size must be positive")
        _check(
            ar.block_size <= m.n_layers,
            "attn_res.block_size cannot exceed the layer count",
        )

    if m.vit.enabled:
        v = m.vit
        _check(v.dim % v.num_heads == 0, "vit.dim must be divisible by vit.num_heads")
        _check(v.patch_size > 0 and v.pixel_shuffle >= 1, "vit patch/shuffle must be positive")

    t = cfg.train
    _check(len(t.curriculum) == len(t.curriculum_step_fractions), "curriculum length mismatch")
    _check(
        all(a < b for a, b in zip(t.curriculum, t.curriculum[1:])),
        "curriculum stages must be strictly increasing",
    )
    _check(
        all(0 < f <= 1 for f in t.curriculum_step_fractions)
        and all(
            a <= b
            for a, b in zip(t.curriculum_step_fractions, t.curriculum_step_fractions[1:])
        ),
        "curriculum_step_fractions must be non-decreasing values in (0, 1]",
    )

    p = t.parallel
    for name in ("pp", "ep", "cp", "tp"):
        _check(getattr(p, name) >= 1, f"parallel.{name} must be >= 1")
    _check(p.zero_stage in (0, 1, 2), "zero_stage must be 0, 1 or 2")
    # The pipeline partitioner distributes layers as evenly as possible, so exact
    # divisibility is not required -- only that every stage receives a layer.
    _check(
        p.pp <= m.n_layers,
        "pipeline degree cannot exceed the layer count",
    )
    _check(
        p.virtual_pipeline_stages >= 1
        and m.n_layers >= p.pp * p.virtual_pipeline_stages,
        "not enough layers for the requested virtual pipeline stages",
    )
    _check(
        moe.n_routed % p.ep == 0 or p.ep == 1,
        "routed expert count must be divisible by the expert-parallel degree",
    )


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------


@dataclass
class ParamCount:
    """Parameter breakdown.  ``total`` excludes the MTP module and the vision
    tower, matching how Table 1 reports them as separate rows."""

    embedding: int = 0
    lm_head: int = 0
    kda: int = 0
    mla: int = 0
    moe: int = 0
    dense_ffn: int = 0
    attn_res: int = 0
    norms: int = 0
    mtp: int = 0
    vit: int = 0
    projector: int = 0
    #: Activated-per-token totals.
    activated: int = 0

    @property
    def backbone(self) -> int:
        return (
            self.embedding
            + self.lm_head
            + self.kda
            + self.mla
            + self.moe
            + self.dense_ffn
            + self.attn_res
            + self.norms
        )

    @property
    def total(self) -> int:
        return self.backbone

    @property
    def total_with_extras(self) -> int:
        return self.backbone + self.mtp + self.vit + self.projector

    def as_dict(self) -> dict[str, int]:
        d = asdict(self)
        d["backbone"] = self.backbone
        d["total_with_extras"] = self.total_with_extras
        return d


def _kda_layer_params(dim: int, kda: KDAConfig) -> int:
    kd, vd = kda.k_dim, kda.v_dim
    n = 0
    n += dim * kd * 2                      # W_q, W_k
    n += dim * vd                          # W_v
    n += 3 * kda.conv_kernel * max(kd, vd)  # depthwise ShortConv over q, k, v
    n += dim * kda.num_heads               # W_beta (one scalar per head, Eq. 2)
    n += dim * kda.alpha_rank              # W_alpha_down
    n += kda.alpha_rank * kd               # W_alpha_up
    n += kd                                # b_alpha
    n += kda.num_heads                     # A_h, the per-head log-scale of Eq. 5
    n += dim * vd                          # W_g, the full-rank output gate (Eq. 6)
    n += vd * dim                          # W_o
    n += kda.head_dim_v                    # head-wise RMSNorm gain
    return n


def _mla_layer_params(dim: int, mla: MLAConfig) -> int:
    n = 0
    if mla.q_lora_rank is None:
        n += dim * mla.qk_dim              # W_q
    else:
        n += dim * mla.q_lora_rank         # W_dq
        n += mla.q_lora_rank               # query latent RMSNorm
        n += mla.q_lora_rank * mla.qk_dim  # W_uq
    n += dim * mla.kv_lora_rank            # W_dkv
    n += mla.kv_lora_rank                  # kv latent RMSNorm
    n += mla.kv_lora_rank * mla.qk_dim     # W_uk
    n += mla.kv_lora_rank * mla.v_dim      # W_uv
    n += dim * mla.v_dim                   # W_g, full-rank output gate (Eq. 7)
    n += mla.v_dim * dim                   # W_o
    return n


def _moe_layer_params(dim: int, moe: MoEConfig) -> tuple[int, int]:
    """Return ``(total, activated)`` parameters for one Stable LatentMoE layer."""
    ell, he, hs = moe.latent_dim, moe.expert_hidden, moe.shared_hidden
    routed_each = 3 * ell * he             # SiTU-GLU: gate, up, down
    shared_each = 3 * dim * hs
    common = (
        dim * ell                          # W_down
        + ell * dim                        # W_up
        + dim * moe.n_routed               # router
        + (ell if moe.rmsnorm_before_up else 0)
    )
    total = common + moe.n_routed * routed_each + moe.n_shared * shared_each
    activated = common + moe.top_k * routed_each + moe.n_shared * shared_each
    return total, activated


def count_vit_params(vit: ViTConfig, model_dim: int) -> tuple[int, int]:
    """Return ``(vit_params, projector_params)``.

    MoonViT-V2 uses RMSNorm and removes every bias term (paper section 2.4).
    """
    if not vit.enabled:
        return 0, 0
    d = vit.dim
    n = vit.patch_size * vit.patch_size * vit.in_channels * d  # patch embedding
    per_layer = 4 * d * d                                       # q, k, v, o
    per_layer += (3 if vit.mlp_glu else 2) * d * vit.mlp_hidden
    per_layer += 2 * d                                          # two RMSNorm gains
    # Factorised attention reuses one projection set across the spatial and
    # temporal passes: images and videos are processed "with fully shared
    # parameters, as in MoonViT-3D" (paper section 2.4), so it adds no weights.
    n += vit.n_layers * per_layer
    n += d                                                      # final norm

    proj_in = d * vit.pixel_shuffle * vit.pixel_shuffle
    proj_hidden = vit.projector_hidden or model_dim
    proj = proj_in * proj_hidden + proj_hidden * model_dim + proj_hidden + model_dim
    return n, proj


def count_params(cfg: Kimi3Config | ModelConfig) -> ParamCount:
    """Analytic parameter count.  Never allocates."""
    m = cfg.model if isinstance(cfg, Kimi3Config) else cfg
    pc = ParamCount()
    schedule = m.layer_schedule()

    pc.embedding = m.vocab_size * m.dim
    pc.lm_head = 0 if m.tie_embeddings else m.vocab_size * m.dim

    kda_each = _kda_layer_params(m.dim, m.kda)
    mla_each = _mla_layer_params(m.dim, m.mla)
    pc.kda = kda_each * sum(1 for k in schedule if k == "kda")
    pc.mla = mla_each * sum(1 for k in schedule if k == "mla")

    moe_total, moe_active = _moe_layer_params(m.dim, m.moe)
    pc.moe = moe_total * m.n_moe_layers
    pc.dense_ffn = 3 * m.dim * m.dense_ffn_hidden * m.n_dense_layers

    # Two RMSNorms per decoder layer plus the final norm.
    pc.norms = 2 * m.dim * m.n_layers + m.dim

    if m.attn_res.enabled:
        units = m.n_sublayers if m.attn_res.granularity == "sublayer" else m.n_layers
        # A learnable pseudo-query per unit plus a shared key-normalisation gain.
        pc.attn_res = units * m.dim + m.dim

    pc.activated = (
        pc.embedding
        + pc.lm_head
        + pc.kda
        + pc.mla
        + moe_active * m.n_moe_layers
        + pc.dense_ffn
        + pc.attn_res
        + pc.norms
    )

    if m.mtp.enabled and m.mtp.n_layers > 0:
        attn_each = kda_each if m.mtp.layer_kind == "kda" else mla_each
        per_mtp = attn_each + moe_total + 2 * m.dim + 2 * m.dim * m.dim
        pc.mtp = per_mtp * m.mtp.n_layers

    pc.vit, pc.projector = count_vit_params(m.vit, m.dim)
    return pc


# ---------------------------------------------------------------------------
# FLOPs and memory
# ---------------------------------------------------------------------------


def flops_per_token(cfg: Kimi3Config | ModelConfig, seq_len: int | None = None) -> dict[str, float]:
    """Forward FLOPs per token, split into dense-matmul and sequence-mixing terms.

    The sequence-mixing term is where the hybrid design pays off: KDA is linear in
    sequence length (fixed-size recurrent state) while only the MLA layers carry a
    quadratic term.
    """
    m = cfg.model if isinstance(cfg, Kimi3Config) else cfg
    seq_len = seq_len or (cfg.train.data.seq_len if isinstance(cfg, Kimi3Config) else 4096)
    pc = count_params(m)

    # Matmul FLOPs are 2 * activated weights (excluding embedding lookup).
    matmul_params = pc.activated - pc.embedding - pc.attn_res - pc.norms
    dense = 2.0 * matmul_params

    # MLA: causal attention averages seq_len/2 keys per query.
    mla_layers = m.n_mla_layers
    per_mla = 2 * 2 * m.mla.num_heads * m.mla.qk_head_dim * (seq_len / 2.0)
    quadratic = mla_layers * per_mla

    # KDA: state update and readout are O(d_k * d_v) per token, independent of
    # sequence length -- this is the property KCP exploits (paper section 5.1.2).
    kda_layers = m.n_kda_layers
    per_kda = 2 * 4 * m.kda.num_heads * m.kda.head_dim_k * m.kda.head_dim_v
    recurrent = kda_layers * per_kda

    return {
        "dense": dense,
        "attention_quadratic": quadratic,
        "kda_recurrent": recurrent,
        "total": dense + quadratic + recurrent,
    }


def estimate_memory(
    cfg: Kimi3Config,
    *,
    bytes_per_param: int = 2,
    optimizer_bytes_per_param: int = 6,
    world_size: int = 1,
) -> dict[str, float]:
    """Rough per-device memory estimate in bytes.

    Accounts for the parallelism plan: experts are sharded by ``ep``, layers by
    ``pp``, optimizer state by ``dp`` under ZeRO, and activations by ``cp``.
    """
    m, t = cfg.model, cfg.train
    p = t.parallel
    pc = count_params(cfg)

    dp = p.dp or max(1, world_size // (p.pp * p.ep * p.cp * p.tp))
    sharded_experts = pc.moe / max(1, p.ep)
    non_expert = pc.total - pc.moe
    per_stage = (non_expert / max(1, p.pp)) + sharded_experts / max(1, p.pp)

    weights = per_stage * bytes_per_param
    optimizer = per_stage * optimizer_bytes_per_param / (dp if p.zero_stage >= 1 else 1)
    grads = per_stage * 4 / (dp if p.zero_stage >= 2 else 1)
    if p.offload_grads_to_cpu:
        grads = 0.0

    seq = t.data.seq_len / max(1, p.cp)
    tokens = seq * t.data.micro_batch_size
    layers_per_stage = m.n_layers / max(1, p.pp)
    # With recomputation only layer boundaries are kept resident.
    per_layer_act = tokens * m.dim * bytes_per_param
    factor = 2.0 if p.activation_policy == "recompute" else 12.0
    activations = layers_per_stage * per_layer_act * factor
    if p.activation_policy == "fp8":
        activations *= 0.5
    # Block AttnRes keeps N block representations alive instead of every layer.
    activations += m.n_attnres_blocks * per_layer_act

    return {
        "weights": weights,
        "optimizer": optimizer,
        "gradients": grads,
        "activations": activations,
        "total": weights + optimizer + grads + activations,
        "dp": float(dp),
    }


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _build(cls: type, data: Any) -> Any:
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    kwargs: dict[str, Any] = {}
    type_hints = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in type_hints:
            raise ConfigError(f"unknown field '{key}' for {cls.__name__}")
        f = type_hints[key]
        ftype = f.type
        # Resolve string annotations produced by ``from __future__ import annotations``.
        if isinstance(ftype, str):
            ftype = _RESOLVE.get(ftype.strip(), None)
        if isinstance(ftype, type) and is_dataclass(ftype) and isinstance(value, dict):
            kwargs[key] = _build(ftype, value)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


_RESOLVE: dict[str, type] = {}


def _register_resolvers() -> None:
    for cls in (
        KDAConfig,
        MLAConfig,
        MoEConfig,
        AttnResConfig,
        MTPConfig,
        ViTConfig,
        ModelConfig,
        OptimConfig,
        DataConfig,
        ParallelConfig,
        TrainConfig,
        Kimi3Config,
    ):
        _RESOLVE[cls.__name__] = cls


_register_resolvers()


def from_dict(data: dict[str, Any]) -> Kimi3Config:
    cfg = _build(Kimi3Config, data)
    cfg.validate()
    return cfg


def to_dict(cfg: Kimi3Config) -> dict[str, Any]:
    return asdict(cfg)


def load_config(path: str) -> Kimi3Config:
    import yaml

    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    return from_dict(data)


def save_config(cfg: Kimi3Config, path: str) -> None:
    import yaml

    with open(path, "w") as fh:
        yaml.safe_dump(to_dict(cfg), fh, sort_keys=False)
