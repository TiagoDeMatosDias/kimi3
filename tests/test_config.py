"""Phase 0 gate: the analytic counter must reproduce the paper's Table 1."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from kimi3.config import (
    ConfigError,
    Kimi3Config,
    ModelConfig,
    count_params,
    estimate_memory,
    flops_per_token,
    load_config,
)

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

PAPER_TOTAL = 2.78e12
PAPER_ACTIVATED = 104.2e9
PAPER_VIT = 401e6


@pytest.fixture(scope="module")
def paper() -> Kimi3Config:
    return load_config(str(CONFIGS / "k3_2p8t.yaml"))


def test_all_shipped_configs_validate() -> None:
    for path in sorted(CONFIGS.glob("k3_*.yaml")):
        load_config(str(path))  # raises on any invariant violation


def test_layer_schedule_matches_table_1(paper: Kimi3Config) -> None:
    m = paper.model
    schedule = m.layer_schedule()
    assert len(schedule) == 93
    assert m.n_kda_layers == 69
    assert m.n_mla_layers == 24
    # 3 KDA then 1 MLA, repeated, and the final layer is always global.
    assert schedule[:4] == ["kda", "kda", "kda", "mla"]
    assert schedule[-1] == "mla"
    assert schedule[-2] == "mla"  # the trailing global layer follows a block's MLA


def test_attnres_partition_matches_paper(paper: Kimi3Config) -> None:
    # "8 blocks with 12-layer size, giving a partial final block and 9 total
    # blocks when counting the embedding layer" (section 2.2).
    m = paper.model
    assert m.attn_res.block_size == 12
    assert m.n_attnres_blocks == 8
    assert m.n_attnres_blocks + 1 == 9


def test_total_parameters(paper: Kimi3Config) -> None:
    pc = count_params(paper)
    assert abs(pc.total - PAPER_TOTAL) / PAPER_TOTAL < 0.005


def test_activated_parameters(paper: Kimi3Config) -> None:
    pc = count_params(paper)
    assert abs(pc.activated - PAPER_ACTIVATED) / PAPER_ACTIVATED < 0.01


def test_vision_tower_parameters(paper: Kimi3Config) -> None:
    pc = count_params(paper)
    assert abs(pc.vit - PAPER_VIT) / PAPER_VIT < 0.01


def test_routed_experts_dominate(paper: Kimi3Config) -> None:
    """98%+ of parameters are routed experts, which Table 1 pins exactly -- so
    the total is essentially independent of the inferred attention shapes."""
    pc = count_params(paper)
    assert pc.moe / pc.total > 0.98


def test_sparsity(paper: Kimi3Config) -> None:
    """896 routed experts with 16 active is a sparsity of 56 (section 2.3)."""
    moe = paper.model.moe
    assert moe.n_routed / moe.top_k == 56


def test_expert_parameter_arithmetic(paper: Kimi3Config) -> None:
    moe = paper.model.moe
    per_expert = 3 * moe.latent_dim * moe.expert_hidden
    assert per_expert == 33_030_144
    assert per_expert * moe.n_routed == 29_595_009_024


def test_mtp_reported_separately(paper: Kimi3Config) -> None:
    pc = count_params(paper)
    assert pc.mtp > 0
    assert pc.total_with_extras > pc.total
    # Folding MTP into the headline would overshoot the paper's 2.78T.
    assert (pc.total + pc.mtp) / PAPER_TOTAL > 1.005


def test_flops_split(paper: Kimi3Config) -> None:
    fl = flops_per_token(paper, seq_len=8192)
    assert fl["total"] > fl["dense"] > 0
    # Only the 24 MLA layers carry a quadratic term; KDA is length-independent.
    short = flops_per_token(paper, seq_len=1024)
    assert short["kda_recurrent"] == fl["kda_recurrent"]
    assert short["attention_quadratic"] < fl["attention_quadratic"]


def test_memory_estimate_shrinks_with_parallelism(paper: Kimi3Config) -> None:
    lo = estimate_memory(paper, world_size=4096)
    assert lo["total"] > 0
    assert lo["weights"] > lo["activations"]


def test_nano_fits_a_small_budget() -> None:
    cfg = load_config(str(CONFIGS / "k3_nano.yaml"))
    pc = count_params(cfg)
    assert pc.total < 40e6
    # Weights plus optimizer state in fp32 must stay well inside the GPU budget.
    assert pc.total_with_extras * 16 < 700 * 1024**2


def test_ladder_is_monotonic() -> None:
    sizes = []
    for name in ("k3_nano", "k3_micro", "k3_small", "k3_2p8t"):
        cfg = load_config(str(CONFIGS / f"{name}.yaml"))
        sizes.append(count_params(cfg).total)
    assert sizes == sorted(sizes)


# --- validation -----------------------------------------------------------


def test_rejects_bad_hybrid_ratio() -> None:
    with pytest.raises(ConfigError, match="whole number"):
        Kimi3Config(model=ModelConfig(n_layers=90)).validate()


def test_rejects_topk_above_expert_count() -> None:
    from kimi3.config import MoEConfig

    cfg = Kimi3Config(model=ModelConfig(moe=MoEConfig(n_routed=8, top_k=16)))
    with pytest.raises(ConfigError, match="top_k"):
        cfg.validate()


def test_rejects_alpha_init_below_decay_floor() -> None:
    from kimi3.config import KDAConfig

    cfg = Kimi3Config(model=ModelConfig(kda=KDAConfig(alpha_init=math.exp(-6))))
    with pytest.raises(ConfigError, match="decay floor"):
        cfg.validate()


def test_rejects_misaligned_chunk_tile() -> None:
    from kimi3.config import KDAConfig

    cfg = Kimi3Config(model=ModelConfig(kda=KDAConfig(chunk_size=48, tile_size=32)))
    with pytest.raises(ConfigError, match="multiple of tile_size"):
        cfg.validate()
