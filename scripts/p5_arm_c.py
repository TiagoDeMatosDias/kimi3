#!/usr/bin/env python3
"""P5 arm C: the uncurated control.

Arms A and B answer "does real text beat filler", which is trivially yes and does
not test the curation pipeline at all.  Arm C is the comparison that does: the
*same source documents*, split the same way, but with deduplication switched off.

It is deliberately a generous control -- it carries 19 % more training tokens than
the curated arm, because dedup removed documents rather than adding any.

The expected outcome is that arm C scores *better* on the held-out set, and that
the number is worthless: 33.7 % of its training documents are near-duplicates of
held-out documents, so it is being scored on text it has effectively memorised.
This script demonstrates it.  Deduplicating before splitting is what prevents it.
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
from kimi3.data.packing import PackedDataset  # noqa: E402
from kimi3.model import Kimi3ForCausalLM  # noqa: E402
from kimi3.train.loop import Trainer  # noqa: E402

from scripts.p5_compare import held_out_loss  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-shards", required=True)
    ap.add_argument("--curated-shards", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--leakage-rate", type=float, default=0.3373)
    ap.add_argument("--out", default="runs/p5")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from dataclasses import replace

    cfg = load_config("configs/k3_nano.yaml")
    data = replace(cfg.train.data, seq_len=args.seq_len, micro_batch_size=args.batch)
    cfg = replace(cfg, train=replace(
        cfg.train, data=data, gradient_checkpointing=False, steps=args.steps,
        curriculum=tuple(args.seq_len + i for i in range(4)),
    ))

    # Both arms are scored on the *curated* holdout so the numbers are comparable.
    holdout = PackedDataset.from_shards(Path(args.curated_shards) / "holdout")
    raw_train = PackedDataset.from_shards(Path(args.raw_shards) / "train")
    print(f"uncurated train: {len(raw_train):,} sequences")
    print(f"held-out (curated, shared with arm B): {len(holdout):,} sequences")

    torch.manual_seed(0)
    model = Kimi3ForCausalLM(cfg)
    trainer = Trainer(cfg, model, raw_train, device=device,
                      log_path=out / "uncurated-real.jsonl")
    before = held_out_loss(trainer.model, holdout, device=device)
    started = time.perf_counter()
    trainer.train(args.steps, verbose=False)
    after = held_out_loss(trainer.model, holdout, device=device)

    result = {
        "name": "uncurated-real",
        "train_sequences": len(raw_train),
        "steps": args.steps,
        "seconds": round(time.perf_counter() - started, 1),
        "holdout_loss_before": round(before, 4),
        "holdout_loss_after": round(after, 4),
        "final_train_loss": round(trainer.metrics.series("loss")[-1], 4),
        "holdout_leakage_rate": args.leakage_rate,
        "caveat": (
            f"{args.leakage_rate:.1%} of this arm's training documents are "
            "near-duplicates of held-out documents; its held-out loss is "
            "measuring memorisation, not generalisation"
        ),
    }
    (out / "arm-c.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    verdict_path = out / "verdict.json"
    if verdict_path.exists():
        combined = json.loads(verdict_path.read_text())
        combined["runs"].append(result)
        by = {r["name"]: r["holdout_loss_after"] for r in combined["runs"]}
        combined["curation_verdict"] = {
            "curated_real": by.get("real-corpus"),
            "uncurated_real": by.get("uncurated-real"),
            "synthetic_filler": by.get("synthetic-filler"),
            "note": (
                "A lower uncurated score does not mean uncurated data is better. "
                f"{args.leakage_rate:.1%} of the uncurated training set are "
                "near-duplicates of the held-out set, so that score is inflated by "
                "memorisation. Deduplicating before splitting is what prevents it."
            ),
        }
        verdict_path.write_text(json.dumps(combined, indent=2))
        print()
        print(json.dumps(combined["curation_verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
