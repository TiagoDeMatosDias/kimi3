#!/usr/bin/env python3
"""Continue training a k3_nano-style checkpoint on (optionally) more data.

``pretrain.py`` deliberately builds a fresh model every run, so it cannot resume.
This script is the missing half: it loads a saved checkpoint (weights + Muon/AdamW
state + step counter), swaps in new or additional data, and runs ``--steps`` more
optimizer steps.

The one thing it must get right that the CLI ignores is the LR schedule.  Cosine
decay is keyed off ``train.steps`` at Trainer build time, so re-running
``--steps 500`` on a model already at step 500 would restart warmup and spike the
LR.  This script keeps the schedule continuous: it rebuilds the horizon to
``resumed_step + new_steps`` (overridable with ``--total``), so cosine picks up
from the middle and decays to the end instead of jumping.

    python scripts/continue_train.py --config configs/k3_nano.yaml \
        --resume runs/nano/k3_nano.pt \
        --text-dir runs/edinet-corpus --text-dir path/to/more_data \
        --steps 500 --out runs/nano/k3_nano-2.pt

``--text-dir`` is repeatable; the previous corpus and the new one are merged and
deduplicated (first occurrence wins), so re-adding ``runs/edinet-corpus`` is
harmless.  The metrics log defaults to the same ``out_dir/metrics.jsonl`` as the
original run -- ``MetricLog`` appends, so the new curve extends run 1's.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch

from kimi3.config import Kimi3Config, load_config
from kimi3.data.curriculum import ContextCurriculum
from kimi3.data.preprocess import resolve_preprocess_workers
from kimi3.model import Kimi3ForCausalLM
from kimi3.optim.schedules import lr_lambda_for
from kimi3.train.loop import Trainer, resolve_device
from kimi3.train.pretrain import _apply_overrides, build_dataset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/k3_nano.yaml")
    ap.add_argument("--resume", required=True, help="saved training checkpoint (model + optimizer + state)")
    ap.add_argument(
        "--steps", type=int, default=None,
        help="additional optimizer steps to run (default: train.steps from the config)",
    )
    ap.add_argument(
        "--total", type=int, default=None,
        help="LR-schedule horizon for the combined run (default: resumed_step + steps). "
             "Cosine bottoms out here, so keep it = final step you want.",
    )
    ap.add_argument("--out", default=None, help="new checkpoint path (default: <out_dir>/<name>-cont.pt)")
    ap.add_argument("--log", default=None, help="metrics JSONL (default: appends to <out_dir>/metrics.jsonl)")
    ap.add_argument("--text-dir", action="append", default=[], metavar="DIR",
                    help="directory of .txt/.md documents; repeatable")
    ap.add_argument("--jsonl", action="append", default=[], metavar="PATH",
                    help="JSONL file with one document per line; repeatable")
    ap.add_argument("--text-key", default="text", help="JSONL field holding the text")
    ap.add_argument("--shards", default=None, metavar="DIR",
                    help="pre-packed shard directory (skips tokenisation and packing)")
    ap.add_argument("--docs", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel raw-text preprocessing workers (default: up to 4; use 1 to disable)",
    )
    ap.add_argument(
        "--dedupe",
        choices=("none", "exact", "fuzzy"),
        default="exact",
        help="raw-text deduplication mode (default: exact; fuzzy uses compact sketches)",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="preprocessing cache root (default: <out_dir>/preprocess-cache)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="disable incremental raw-text preprocessing cache",
    )
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true",
                    help="pin every curriculum stage to the working seq_len")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config)
    cfg = _apply_overrides(cfg, args)
    additional = args.steps or cfg.train.steps
    preprocess_workers = resolve_preprocess_workers(args.workers)
    cache_dir = None if args.no_cache else (args.cache_dir or str(Path(cfg.train.out_dir) / "preprocess-cache"))

    if args.shards is None:
        print(
            f"preprocessing workers: {preprocess_workers}; dedupe: {args.dedupe}; "
            f"cache: {cache_dir or 'disabled'}"
        )
    dataset = build_dataset(
        cfg,
        n_docs=args.docs,
        text_dirs=tuple(args.text_dir),
        jsonl_paths=tuple(args.jsonl),
        shards=args.shards,
        text_key=args.text_key,
        workers=preprocess_workers,
        dedupe_mode=args.dedupe,
        cache_dir=cache_dir,
    )
    origin = (
        f"shards {args.shards}" if args.shards
        else ", ".join([*args.text_dir, *args.jsonl]) or
        (", ".join(cfg.train.data.sources) if cfg.train.data.sources else "synthetic")
    )
    print(f"dataset: {len(dataset)} packed sequences of {dataset.seq_len} tokens from {origin}")

    device = torch.device(args.device) if args.device else resolve_device(cfg.train.device)
    model = Kimi3ForCausalLM(cfg)
    log_path = Path(args.log or Path(cfg.train.out_dir) / "metrics.jsonl")
    trainer = Trainer(cfg, model, dataset, log_path=log_path, device=device)

    trainer.load(args.resume)
    resumed = trainer.state.step
    print(f"resumed at step {resumed} (tokens seen: {trainer.state.tokens:,})")

    # Keep the cosine schedule continuous: horizon = final step of the combined run.
    total = args.total or (resumed + additional)
    horizon = replace(cfg.train, steps=total)
    trainer.lr_lambda = lr_lambda_for(horizon.optim, total)
    trainer.curriculum = ContextCurriculum(
        horizon.curriculum, horizon.curriculum_step_fractions, total
    )
    print(f"running {additional} more steps; LR horizon {total} (cosine picks up at step {resumed})")

    trainer.train(additional)

    out = args.out or Path(cfg.train.out_dir) / f"{cfg.name}-cont-{total}.pt"
    trainer.save(out)
    print(f"saved checkpoint to {out}")

    losses = trainer.metrics.smoothed("loss", window=5)
    if len(losses) >= 2:
        print(f"smoothed loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
