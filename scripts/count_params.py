#!/usr/bin/env python3
"""Analytic parameter / FLOP / memory report for a Kimi K3 config.

    python scripts/count_params.py configs/k3_2p8t.yaml

Nothing is allocated, so the 2.8T configuration can be audited anywhere.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kimi3.config import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    Kimi3Config,
    count_params,
    estimate_memory,
    flops_per_token,
    load_config,
)

# Paper targets (Table 1) used for the Phase 0 gate.
PAPER_TOTAL = 2.78e12
PAPER_ACTIVATED = 104.2e9
PAPER_VIT = 401e6


def human(n: float) -> str:
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:,.3f}{unit}"
    return f"{n:,.0f}"


def report(cfg: Kimi3Config, *, check: bool) -> int:
    m = cfg.model
    pc = count_params(cfg)
    schedule = m.layer_schedule()

    print(f"config: {cfg.name}")
    print(
        f"  layers        {m.n_layers}  "
        f"({m.n_kda_layers} KDA + {m.n_mla_layers} MLA, "
        f"{m.hybrid_ratio}:1"
        f"{' + trailing global' if m.trailing_global else ''})"
    )
    print(f"  schedule      {''.join('K' if k == 'kda' else 'M' for k in schedule)}")
    print(f"  dim           {m.dim}   vocab {m.vocab_size:,}")
    print(
        f"  MoE           {m.moe.n_routed} routed + {m.moe.n_shared} shared, "
        f"top-{m.moe.top_k}, latent {m.moe.latent_dim}, hidden {m.moe.expert_hidden}"
    )
    print(
        f"  AttnRes       {m.n_attnres_blocks} blocks of {m.attn_res.block_size} layers "
        f"(+embedding = {m.n_attnres_blocks + 1} sources), {m.attn_res.granularity}"
    )
    print()

    rows = [
        ("embedding", pc.embedding),
        ("lm_head", pc.lm_head),
        ("kda", pc.kda),
        ("mla", pc.mla),
        ("moe", pc.moe),
        ("dense_ffn", pc.dense_ffn),
        ("attn_res", pc.attn_res),
        ("norms", pc.norms),
    ]
    print("  backbone breakdown")
    for name, value in rows:
        share = 100.0 * value / pc.total if pc.total else 0.0
        print(f"    {name:<14}{human(value):>12}   {share:5.2f}%")
    print(f"    {'TOTAL':<14}{human(pc.total):>12}")
    print()
    print(f"  activated/token {human(pc.activated):>12}   "
          f"({100.0 * pc.activated / pc.total:.2f}% of total)")
    print(f"  mtp module      {human(pc.mtp):>12}   (reported separately, as in Table 1)")
    print(f"  vision tower    {human(pc.vit):>12}")
    print(f"  projector       {human(pc.projector):>12}")
    print(f"  grand total     {human(pc.total_with_extras):>12}")
    print()

    fl = flops_per_token(cfg)
    print(f"  fwd FLOPs/token @ seq {cfg.train.data.seq_len:,}")
    print(f"    dense matmul  {human(fl['dense']):>12}")
    print(f"    mla quadratic {human(fl['attention_quadratic']):>12}")
    print(f"    kda recurrent {human(fl['kda_recurrent']):>12}")
    print(f"    total         {human(fl['total']):>12}")
    print()

    world = max(1, cfg.train.parallel.pp * cfg.train.parallel.ep * cfg.train.parallel.cp)
    mem = estimate_memory(cfg, world_size=world)
    gib = 1024**3
    print(f"  per-device memory estimate (world={world}, dp={int(mem['dp'])})")
    for key in ("weights", "optimizer", "gradients", "activations", "total"):
        print(f"    {key:<14}{mem[key] / gib:>10.2f} GiB")

    if not check:
        return 0

    print()
    ok = True
    for label, got, want, tol in (
        ("total", pc.total, PAPER_TOTAL, 0.005),
        ("activated", pc.activated, PAPER_ACTIVATED, 0.01),
        ("vit", pc.vit, PAPER_VIT, 0.01),
    ):
        err = abs(got - want) / want
        status = "PASS" if err <= tol else "FAIL"
        ok &= err <= tol
        print(
            f"  gate {label:<10}{human(got):>12} vs paper {human(want):>10}"
            f"   err {err * 100:6.3f}%  (tol {tol * 100:.1f}%)  {status}"
        )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="path to a YAML config")
    ap.add_argument(
        "--check",
        action="store_true",
        help="assert the paper's Table 1 figures (Phase 0 gate)",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    return report(cfg, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
