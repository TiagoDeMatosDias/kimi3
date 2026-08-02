#!/usr/bin/env python3
"""Training cost model for the K3 scale ladder.

    python scripts/cost_model.py                      # the whole ladder
    python scripts/cost_model.py --config configs/k3_2p8t.yaml --tokens 20e12
    python scripts/cost_model.py --hardware b200 --mfu 0.30 --price 4.0

Everything is derived from the repository's own analytic counter, so the numbers
move when the architecture does.  The model is deliberately simple:

    training FLOPs  =  3 x forward FLOPs per token  x  tokens
    GPU-hours       =  training FLOPs / (peak dense FLOP/s  x  MFU)
    cost            =  GPU-hours x price per GPU-hour

The factor of 3 is the standard forward+backward accounting (backward costs about
twice the forward).  Forward FLOPs per token come from
:func:`kimi3.config.flops_per_token`, which splits the dense-matmul term from the
attention term -- for K3 the latter is small because only the 24 Gated MLA layers
carry a quadratic cost, which is what the 3:1 hybrid exploits.

**Calibration.** With ``mfu = 0.35`` this model reproduces DeepSeek-V3's published
pre-training cost to within a few percent: 37 B activated over 14.8 T tokens is
3.29e24 FLOPs, and their reported 2.664 M H800 GPU-hours implies 343 TFLOP/s
sustained, i.e. 34.7 % of the 989 TFLOP/s BF16 dense peak.  That is the single
assumption this model is most sensitive to, and it is anchored to a real frontier MoE run
rather than picked.

**What this model does not include** -- see the notes printed at the end: data
acquisition and preprocessing, failed runs and restarts, post-training RL,
inference for evaluation, and the salaries that dominate a real budget.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kimi3.config import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    Kimi3Config,
    count_params,
    flops_per_token,
    load_config,
)


@dataclass(frozen=True)
class Hardware:
    name: str
    #: Dense BF16 peak, TFLOP/s (no sparsity).
    peak_tflops: float
    memory_gb: float
    #: Indicative large-contract price per GPU-hour, USD.
    price: float

    @property
    def peak_flops(self) -> float:
        return self.peak_tflops * 1e12


HARDWARE = {
    "a100": Hardware("A100 80GB", 312.0, 80, 1.20),
    "h100": Hardware("H100 SXM", 989.0, 80, 2.20),
    "h200": Hardware("H200 SXM", 989.0, 141, 2.70),
    "b200": Hardware("B200", 2250.0, 192, 5.00),
    "gb200": Hardware("GB200 NVL72 (per GPU)", 2500.0, 192, 5.50),
}

#: Token budgets used when none is given.  The small rungs follow a
#: Chinchilla-ish ~20 tokens per total parameter; the 2.8T entry is set to
#: frontier practice (Kimi K2 used 15.5T) rather than to a scaling law, because
#: at that size runs are compute-constrained, not data-constrained.
DEFAULT_TOKENS = {
    "k3_nano": 0.4e9,
    "k3_micro": 20e9,
    "k3_small": 300e9,
    "k3_2p8t": 15e12,
}

#: Bytes per parameter held by the optimizer: BF16 weights + FP32 master copy +
#: FP32 Muon momentum.  Muon keeps one buffer, so this is cheaper than AdamW's two.
BYTES_PER_PARAM_STATE = 2 + 4 + 4


@dataclass
class CostEstimate:
    name: str
    total_params: float
    activated: float
    tokens: float
    flops: float
    attn_share: float
    gpu_hours: float
    cost_low: float
    cost_high: float
    min_gpus_memory: int
    days_at_cluster: dict[int, float]


def estimate(
    cfg: Kimi3Config,
    name: str,
    *,
    tokens: float,
    hw: Hardware,
    mfu: float,
    seq_len: int,
    price_range: tuple[float, float],
    clusters: tuple[int, ...],
) -> CostEstimate:
    pc = count_params(cfg)
    fl = flops_per_token(cfg, seq_len=seq_len)

    training_flops = 3.0 * fl["total"] * tokens
    attn_share = fl["attention_quadratic"] / fl["total"]

    sustained = hw.peak_flops * mfu
    gpu_seconds = training_flops / sustained
    gpu_hours = gpu_seconds / 3600.0

    # Minimum cluster from state alone: weights + master copy + Muon momentum,
    # sharded across data-parallel ranks.  Activations, gradients, and the
    # communication buffers need real headroom on top, so this is a floor.
    state_bytes = pc.total * BYTES_PER_PARAM_STATE
    usable = hw.memory_gb * 1e9 * 0.80
    min_gpus = max(1, int(-(-state_bytes // usable)))

    return CostEstimate(
        name=name,
        total_params=pc.total,
        activated=pc.activated,
        tokens=tokens,
        flops=training_flops,
        attn_share=attn_share,
        gpu_hours=gpu_hours,
        cost_low=gpu_hours * price_range[0],
        cost_high=gpu_hours * price_range[1],
        min_gpus_memory=min_gpus,
        days_at_cluster={n: gpu_hours / n / 24.0 for n in clusters},
    )


def human(n: float, unit: str = "") -> str:
    for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return f"{n / scale:,.2f}{suffix}{unit}"
    return f"{n:,.2f}{unit}"


def money(n: float) -> str:
    if n >= 1e6:
        return f"${n / 1e6:,.1f}M"
    if n >= 1e3:
        return f"${n / 1e3:,.1f}K"
    return f"${n:,.0f}"


def report(estimates: list[CostEstimate], hw: Hardware, mfu: float,
           price_range: tuple[float, float], clusters: tuple[int, ...]) -> None:
    print(f"hardware   {hw.name}: {hw.peak_tflops:,.0f} TFLOP/s BF16 dense, "
          f"{hw.memory_gb:.0f} GB")
    print(f"assumption MFU {mfu:.0%}  (DeepSeek-V3's published run implies 34.7%)")
    print(f"price      ${price_range[0]:.2f}-${price_range[1]:.2f} per GPU-hour")
    print()

    head = f"{'config':<10}{'total':>10}{'active':>10}{'tokens':>10}{'FLOPs':>11}{'GPU-hours':>13}{'cost':>20}"
    print(head)
    print("-" * len(head))
    for e in estimates:
        cost = f"{money(e.cost_low)} - {money(e.cost_high)}"
        print(
            f"{e.name:<10}{human(e.total_params):>10}{human(e.activated):>10}"
            f"{human(e.tokens):>10}{e.flops:>11.2e}{human(e.gpu_hours):>13}{cost:>20}"
        )

    print()
    print("wall-clock (days) by cluster size, and the memory floor")
    header = f"{'config':<10}" + "".join(f"{f'{n} GPU':>12}" for n in clusters) + f"{'min GPUs':>11}"
    print(header)
    print("-" * len(header))
    for e in estimates:
        row = f"{e.name:<10}"
        for n in clusters:
            d = e.days_at_cluster[n]
            row += f"{d:>11.2f}d" if d >= 0.01 else f"{d * 24:>11.2f}h"
        row += f"{e.min_gpus_memory:>11,}"
        print(row)

    print()
    print("attention share of forward FLOPs (the 3:1 hybrid's payoff)")
    for e in estimates:
        print(f"  {e.name:<10}{e.attn_share:>7.1%}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--tokens", type=float, default=None)
    ap.add_argument("--hardware", default="h100", choices=sorted(HARDWARE))
    ap.add_argument("--mfu", type=float, default=0.35)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--price", type=float, default=None,
                    help="override the price per GPU-hour (single value)")
    ap.add_argument("--price-range", type=float, nargs=2, default=None)
    ap.add_argument("--clusters", type=int, nargs="+",
                    default=[8, 512, 4096, 16384])
    args = ap.parse_args()

    hw = HARDWARE[args.hardware]
    if args.price is not None:
        price_range = (args.price, args.price)
    elif args.price_range is not None:
        price_range = (args.price_range[0], args.price_range[1])
    else:
        price_range = (hw.price * 0.7, hw.price * 1.4)

    paths = args.config or [f"configs/{n}.yaml" for n in DEFAULT_TOKENS]
    estimates = []
    for path in paths:
        cfg = load_config(path)
        name = Path(path).stem
        tokens = args.tokens if args.tokens else DEFAULT_TOKENS.get(name, 1e12)
        estimates.append(
            estimate(
                cfg, name,
                tokens=tokens, hw=hw, mfu=args.mfu, seq_len=args.seq_len,
                price_range=price_range, clusters=tuple(args.clusters),
            )
        )

    report(estimates, hw, args.mfu, price_range, tuple(args.clusters))

    print()
    print("not included in the figures above:")
    print("  - data acquisition, cleaning, dedup, and the rephrasing pipeline of section 3.1")
    print("  - failed runs, restarts, and the scaling-law sweeps of section 3.2")
    print("  - post-training RL, which for a reasoning model of this class is a")
    print("    large fraction of pre-training and can exceed it")
    print("  - the 51.2M sandboxes across 1.5M images that section 5.3.2 reports")
    print("  - evaluation inference, storage, interconnect, and staff")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
