#!/usr/bin/env python3
"""From the model you just ran to the one in the paper -- same code, four configs.

    python3 demos/5_scale_ladder.py

Nothing in ``kimi3/`` branches on scale. Width, depth, expert count and
parallelism degrees are configuration, so the 19.8M model in the other demos and
the paper's 2.8T model are the same source file with different YAML.

This allocates nothing. Every figure is computed analytically from the config,
which is the only way to ask "what would it cost" about a model that will not fit
on the machine asking.
"""

from __future__ import annotations

from pathlib import Path

from _shared import ROOT

from kimi3.config import count_params, flops_per_token, load_config

LADDER = [
    ("k3_nano", "ran in demos 1-4, on this CPU"),
    ("k3_micro", "multi-process parity checks"),
    ("k3_small", "first real multi-node run"),
    ("k3_2p8t", "the paper's configuration"),
]

#: 20 tokens per parameter, the Chinchilla-ish sizing the plan used throughout.
TOKENS_PER_PARAM = 20
#: H100 at bf16, with a generous 40 % model-FLOPs utilisation.
GPU_FLOPS, MFU = 989e12, 0.40


def fmt(n: float, unit: str = "") -> str:
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= scale:
            return f"{n/scale:.1f}{suffix}{unit}"
    return f"{n:.0f}{unit}"


def main() -> int:
    rows = []
    for name, note in LADDER:
        path = Path(ROOT) / "configs" / f"{name}.yaml"
        if not path.exists():
            continue
        cfg = load_config(path)
        pc = count_params(cfg)
        # ``flops_per_token`` breaks the cost down (dense, quadratic attention,
        # KDA recurrence); the ladder only needs the total.
        fpt = flops_per_token(cfg)["total"]
        tokens = pc.activated * TOKENS_PER_PARAM
        # 3x forward FLOPs is the usual forward+backward approximation.
        gpu_hours = (3 * fpt * tokens) / (GPU_FLOPS * MFU) / 3600
        rows.append((name, pc, fpt, tokens, gpu_hours, note))

    print(f"{'config':<11} {'total':>9} {'active':>9} {'layers':>7} {'experts':>8} "
          f"{'FLOPs/tok':>10} {'20x tokens':>11} {'GPU-hours':>11}")
    print("─" * 92)
    for name, pc, fpt, tokens, hours, _ in rows:
        cfg = load_config(Path(ROOT) / "configs" / f"{name}.yaml")
        print(f"{name:<11} {fmt(pc.total):>9} {fmt(pc.activated):>9} "
              f"{cfg.model.n_layers:>7} {cfg.model.moe.n_routed:>8} "
              f"{fmt(fpt):>10} {fmt(tokens):>11} {fmt(hours):>11}")
    print()
    for name, _, _, _, _, note in rows:
        print(f"  {name:<11} {note}")

    print("\nGPU-hours assume H100 bf16 at 40 % MFU and 3x forward FLOPs for the")
    print("backward pass. They are the honest order of magnitude, not a quote --")
    print("real runs lose time to data loading, checkpointing and failures.")
    print("\nCheck any config yourself, still without allocating anything:")
    print("  python3 scripts/count_params.py configs/k3_2p8t.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
