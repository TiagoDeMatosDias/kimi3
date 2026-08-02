#!/usr/bin/env python3
"""P5 curation test: does deduplication actually earn its place?

Arms A and B of ``p5_compare.py`` establish only that real text beats gibberish.
This script runs the comparison that tests the pipeline itself: the *same source
documents*, the same provenance-aware split, deduplication on versus off.

Both arms are treated identically -- same subsample size, same steps, same seed,
same held-out set -- so the only difference is curation.

Results are written after every evaluation interval rather than at the end, so an
interrupted run still yields a usable datapoint instead of nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kimi3.config import load_config  # noqa: E402
from kimi3.data.packing import PackedBatch, PackedDataset  # noqa: E402
from kimi3.model import Kimi3ForCausalLM  # noqa: E402
from kimi3.train.loop import Trainer  # noqa: E402


def subsample(ds: PackedDataset, n: int, seed: int = 0) -> PackedDataset:
    """Random subsample, so the pool's distribution is preserved.

    300 steps at batch 8 touch 2,400 sequences; holding 400k in memory is waste.
    Taking a *prefix* would not do -- shards are ordered by document, so the first
    n sequences are the first documents alphabetically, not a sample.
    """
    if len(ds) <= n:
        return ds
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    out = PackedDataset.__new__(PackedDataset)
    out.seq_len = ds.seq_len
    out.pad_id = ds.pad_id
    out.input_ids = ds.input_ids[idx].clone()
    out.labels = ds.labels[idx].clone()
    out.doc_ids = ds.doc_ids[idx].clone()
    out.generator = torch.Generator().manual_seed(seed)
    return out


@torch.no_grad()
def held_out_loss(model, ds, *, batches=24, batch_size=4, device=None) -> float:
    model.eval()
    total = 0.0
    gen = torch.Generator().manual_seed(1234)
    for _ in range(batches):
        idx = torch.randint(0, len(ds), (batch_size,), generator=gen)
        b = PackedBatch(ds.input_ids[idx], ds.labels[idx], ds.doc_ids[idx]).to(device)
        out = model(b.input_ids, labels=b.labels, doc_ids=b.doc_ids)
        total += float(out.lm_loss.detach())
    model.train()
    return total / batches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", required=True)
    ap.add_argument("--uncurated", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--pool", type=int, default=60000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--leakage-rate", type=float, default=0.3373)
    ap.add_argument("--out", default="runs/p5-curation")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "curation.json"

    from dataclasses import replace

    cfg = load_config("configs/k3_nano.yaml")
    data = replace(cfg.train.data, seq_len=args.seq_len, micro_batch_size=args.batch)
    cfg = replace(cfg, train=replace(
        cfg.train, data=data, gradient_checkpointing=False, steps=args.steps,
        curriculum=tuple(args.seq_len + i for i in range(4)),
    ))

    holdout = PackedDataset.from_shards(Path(args.curated) / "holdout")
    arms = {
        "curated": subsample(PackedDataset.from_shards(Path(args.curated) / "train"), args.pool),
        "uncurated": subsample(PackedDataset.from_shards(Path(args.uncurated) / "train"), args.pool),
    }
    print(f"held-out: {len(holdout):,} sequences (curated split, shared by both arms)")
    for name, ds in arms.items():
        print(f"{name:<10}: {len(ds):,} sequences (pool capped at {args.pool:,})")

    results: dict = {
        "steps": args.steps, "pool": args.pool, "seq_len": args.seq_len,
        "batch": args.batch, "leakage_rate": args.leakage_rate, "arms": {},
    }

    for name, ds in arms.items():
        torch.manual_seed(0)
        model = Kimi3ForCausalLM(cfg)
        trainer = Trainer(cfg, model, ds, device=device, log_path=out / f"{name}.jsonl")
        trace = [{"step": 0, "holdout_loss": round(held_out_loss(trainer.model, holdout, device=device), 4)}]
        started = time.perf_counter()
        done = 0
        while done < args.steps:
            chunk = min(args.eval_every, args.steps - done)
            trainer.train(chunk, verbose=False)
            done += chunk
            trace.append({
                "step": done,
                "holdout_loss": round(held_out_loss(trainer.model, holdout, device=device), 4),
            })
            results["arms"][name] = {
                "train_sequences": len(ds),
                "seconds": round(time.perf_counter() - started, 1),
                "trace": trace,
                "holdout_loss": trace[-1]["holdout_loss"],
                "final_train_loss": round(trainer.metrics.series("loss")[-1], 4),
            }
            # Written every interval, so a kill leaves a usable datapoint.
            result_path.write_text(json.dumps(results, indent=2))
            print(f"  {name} step {done}/{args.steps}: holdout {trace[-1]['holdout_loss']:.4f}", flush=True)

    a = results["arms"].get("curated", {}).get("holdout_loss")
    b = results["arms"].get("uncurated", {}).get("holdout_loss")
    if a is not None and b is not None:
        results["verdict"] = {
            "curated_holdout_loss": a,
            "uncurated_holdout_loss": b,
            "uncurated_appears_better": b < a,
            "interpretation": (
                f"{args.leakage_rate:.1%} of the uncurated arm's training documents are "
                "near-duplicates of held-out documents. A lower score for that arm is "
                "measuring memorisation, not generalisation -- which is the case for "
                "deduplicating before splitting."
            ),
        }
        result_path.write_text(json.dumps(results, indent=2))
        print()
        print(json.dumps(results["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
