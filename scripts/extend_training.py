#!/usr/bin/env python3
"""Resumable continued training, written to test whether the unmet half of the P5
gate was reachable at all.

The gate asks for a lower held-out loss *and* recognisable output. At 300 steps
the first was met decisively (6.2726 -> 1.9164) and the second was not: the model
produced Python-shaped tokens without valid syntax. Either more training closed
that, or nano could not reach it -- and establishing which is a real answer.

**It closed.** Over 3,000 steps held-out loss reached 0.8434 and parser validity
went from 0.1389 to 0.7021 (480 generations), against 0.8182 for the training
corpus itself and 0.0417 for a filler-trained control. The criterion was
budget-limited, not unreachable.

Every chunk saves a checkpoint, a held-out score, a scored generation set and a
few readable samples before returning, so progress survives interruption and
re-running continues where it stopped. Checkpoints are kept per step, not just
rolled forward: a rate measured on too few generations can only be re-measured
while the weights still exist.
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
from kimi3.data.tokenizer import ByteTokenizer  # noqa: E402
from kimi3.eval.sample_quality import score_samples  # noqa: E402
from kimi3.model import Kimi3ForCausalLM  # noqa: E402
from kimi3.train.loop import Trainer  # noqa: E402
from scripts.score_samples import (  # noqa: E402
    CODE_PROMPTS,
    PROSE_PROMPTS,
    generate_many,
)


@torch.no_grad()
def held_out_loss(model, ds, *, batches=32, bs=4, device=None) -> float:
    model.eval()
    total = 0.0
    gen = torch.Generator().manual_seed(1234)
    for _ in range(batches):
        i = torch.randint(0, len(ds), (bs,), generator=gen)
        b = PackedBatch(ds.input_ids[i], ds.labels[i], ds.doc_ids[i]).to(device)
        total += float(model(b.input_ids, labels=b.labels, doc_ids=b.doc_ids).lm_loss.detach())
    model.train()
    return total / batches


@torch.no_grad()
def sample(model, tok, prompts, *, n=120, device=None) -> dict[str, str]:
    model.eval()
    out = {}
    for p in prompts:
        ids = torch.tensor([tok.encode(p)], dtype=torch.long, device=device)
        gen = model.generate(ids, max_new_tokens=n, temperature=0.6, top_p=0.9)
        out[p] = tok.decode(gen[0].tolist())
    model.train()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--chunk", type=int, default=200, help="steps per invocation")
    ap.add_argument("--target", type=int, default=3000, help="total steps to reach")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pool", type=int, default=80000)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--out", default="runs/extended")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--score-n", type=int, default=8,
                    help="generations per prompt for the quality score")
    ap.add_argument("--no-keep-checkpoints", dest="keep_checkpoints",
                    action="store_false",
                    help="do not retain a per-step copy of each chunk's weights")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    # The GPU is only worth using when there is genuinely room; nano plus its
    # optimizer state and activations needs well under a gigabyte, but an OOM
    # mid-chunk loses the chunk.
    if args.device == "auto":
        device = torch.device("cpu")
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free > 1_500_000_000:
                device = torch.device("cuda")
    else:
        device = torch.device(args.device)
    print(f"device: {device}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "progress.json"
    ckpt_path = out / "model.pt"

    from dataclasses import replace

    cfg = load_config("configs/k3_nano.yaml")
    data = replace(cfg.train.data, seq_len=args.seq_len, micro_batch_size=args.batch)
    cfg = replace(cfg, train=replace(
        cfg.train, data=data, gradient_checkpointing=False, steps=args.target,
        curriculum=tuple(args.seq_len + i for i in range(4)),
    ))

    shards = Path(args.shards)
    train_ds = PackedDataset.from_shards(shards / "train")
    if len(train_ds) > args.pool:
        idx = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(0))[: args.pool]
        train_ds.input_ids = train_ds.input_ids[idx].clone()
        train_ds.labels = train_ds.labels[idx].clone()
        train_ds.doc_ids = train_ds.doc_ids[idx].clone()
    holdout = PackedDataset.from_shards(shards / "holdout")
    tok = ByteTokenizer(512)

    progress = json.loads(state_path.read_text()) if state_path.exists() else {"steps": 0, "history": []}
    if progress["steps"] >= args.target:
        print(json.dumps({"done": True, **progress["history"][-1]}, indent=2))
        return 0

    torch.manual_seed(0)
    model = Kimi3ForCausalLM(cfg)
    trainer = Trainer(cfg, model, train_ds, device=device, log_path=out / "train.jsonl")
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        trainer.model.load_state_dict(blob["model"])
        trainer.optimizer.load_state_dict(blob["optimizer"])
        trainer.state.step = progress["steps"]

    steps = min(args.chunk, args.target - progress["steps"])
    started = time.perf_counter()
    trainer.train(steps, verbose=False)
    progress["steps"] += steps

    loss = held_out_loss(trainer.model, holdout, device=device)
    samples = sample(trainer.model, tok, ["def ", "import ", "class "], device=device)
    # Three eyeballed samples cannot decide "recognisable Python and English".
    # ``scored`` draws enough of them for a rate to mean something; the three
    # above are kept only so the trajectory stays readable by eye.
    scored = generate_many(
        trainer.model, tok, CODE_PROMPTS + PROSE_PROMPTS,
        n_each=args.score_n, max_new=100, device=device,
    )
    entry = {
        "steps": progress["steps"],
        "holdout_loss": round(loss, 4),
        "seconds": round(time.perf_counter() - started, 1),
        # ``device`` and ``n_each`` belong with the score, not beside it: CPU and
        # CUDA sample from different RNG streams, so a rate recorded without them
        # cannot be compared against another chunk's.
        "quality": {
            **score_samples(scored, code_prefixes=CODE_PROMPTS).as_dict(),
            "device": str(device),
            "n_each": args.score_n,
        },
        "samples": {k: v[:150] for k, v in samples.items()},
    }
    progress["history"].append(entry)

    trainer.save(ckpt_path)
    # ``model.pt`` is the resume point and gets overwritten every chunk.  Keep a
    # per-step copy as well: a rate measured from a few dozen generations may need
    # re-measuring with more, and that is impossible once the weights are gone.
    # The 2,200-step checkpoint of the original run was lost exactly this way.
    if args.keep_checkpoints:
        import shutil

        shutil.copy2(ckpt_path, out / f"ckpt-{progress['steps']}.pt")
    state_path.write_text(json.dumps(progress, indent=2))
    print(json.dumps(entry, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
