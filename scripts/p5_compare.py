#!/usr/bin/env python3
"""P5: does real data actually train a better model than synthetic filler?

A controlled experiment.  Same architecture, same tokenizer, same step count, same
seed, same optimizer -- only the training data differs.  Both models are then
evaluated on the *same* held-out set of real text, drawn by the provenance-aware
split so no held-out document shares a dedup cluster with anything in training.

If the real-data model does not win here, the corpus pipeline has not earned its
existence.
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
from kimi3.train.pretrain import build_dataset  # noqa: E402


@torch.no_grad()
def held_out_loss(model, dataset: PackedDataset, *, batches: int = 24,
                  batch_size: int = 4, device=None) -> float:
    model.eval()
    total, n = 0.0, 0
    gen = torch.Generator().manual_seed(1234)
    for _ in range(batches):
        idx = torch.randint(0, len(dataset), (batch_size,), generator=gen)
        batch = PackedBatch(dataset.input_ids[idx], dataset.labels[idx],
                            dataset.doc_ids[idx]).to(device)
        out = model(batch.input_ids, labels=batch.labels, doc_ids=batch.doc_ids)
        total += float(out.lm_loss.detach())
        n += 1
    return total / max(1, n)


def run(name: str, cfg, dataset, steps: int, holdout, device, log: Path) -> dict:
    torch.manual_seed(0)
    model = Kimi3ForCausalLM(cfg)
    trainer = Trainer(cfg, model, dataset, device=device, log_path=log)
    before = held_out_loss(trainer.model, holdout, device=device)
    started = time.perf_counter()
    trainer.train(steps, verbose=False)
    after = held_out_loss(trainer.model, holdout, device=device)
    return {
        "name": name,
        "train_sequences": len(dataset),
        "steps": steps,
        "seconds": round(time.perf_counter() - started, 1),
        "holdout_loss_before": round(before, 4),
        "holdout_loss_after": round(after, 4),
        "final_train_loss": round(trainer.metrics.series("loss")[-1], 4),
        "checkpoint": None,
        "_trainer": trainer,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="runs/p5")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from dataclasses import replace

    cfg = load_config("configs/k3_nano.yaml")
    data = replace(cfg.train.data, seq_len=args.seq_len, micro_batch_size=args.batch)
    train_cfg = replace(cfg.train, data=data, gradient_checkpointing=False,
                        curriculum=(args.seq_len, args.seq_len + 1, args.seq_len + 2,
                                    args.seq_len + 3),
                        steps=args.steps)
    cfg = replace(cfg, train=train_cfg)

    shards = Path(args.shards)
    real_train = PackedDataset.from_shards(shards / "train")
    holdout = PackedDataset.from_shards(shards / "holdout")
    synthetic = build_dataset(cfg, n_docs=1200).resize(args.seq_len)

    print(f"real train  : {len(real_train):,} sequences of {real_train.seq_len}")
    print(f"synthetic   : {len(synthetic):,} sequences of {synthetic.seq_len}")
    print(f"held-out    : {len(holdout):,} sequences (real text, provenance-split)")
    print()

    results = []
    for name, dataset in (("synthetic-filler", synthetic), ("real-corpus", real_train)):
        r = run(name, cfg, dataset, args.steps, holdout, device, out / f"{name}.jsonl")
        trainer = r.pop("_trainer")
        ckpt = out / f"{name}.pt"
        trainer.save(ckpt)
        r["checkpoint"] = str(ckpt)
        results.append(r)
        print(json.dumps(r, indent=1))

    synth, real = results
    verdict = {
        "gate": "real-corpus beats synthetic-filler on real held-out text",
        "synthetic_holdout_loss": synth["holdout_loss_after"],
        "real_holdout_loss": real["holdout_loss_after"],
        "improvement": round(synth["holdout_loss_after"] - real["holdout_loss_after"], 4),
        "passed": real["holdout_loss_after"] < synth["holdout_loss_after"],
    }
    (out / "verdict.json").write_text(json.dumps({"runs": results, "verdict": verdict}, indent=2))
    print()
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
