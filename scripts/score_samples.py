#!/usr/bin/env python3
"""Score a checkpoint's generations against the corpus that trained it.

The P5 gate's second half -- "recognisable Python and English rather than Markov
soup" -- was recorded as three eyeballed samples per checkpoint.  Three samples
cannot support a rate, and "recognisable" cannot be adjudicated by whoever is
reading.  This script fixes both: it generates enough samples for the rate to
mean something, and it scores *real held-out text* under the identical scorers so
the model is compared to the corpus ceiling rather than to an assumed 1.0.

The ceiling matters.  Real corpus lines are not all valid Python either --
a continuation line is not a statement -- so a model at 0.6 might be at 90 % of
what the data itself supports, or at 60 % of a perfect ceiling.  Only measuring
both distinguishes those.

    python3 scripts/score_samples.py --ckpt runs/extended/model.pt \
        --shards path/to/shards
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kimi3.config import load_config  # noqa: E402
from kimi3.data.packing import PackedDataset  # noqa: E402
from kimi3.data.tokenizer import ByteTokenizer  # noqa: E402
from kimi3.eval.sample_quality import (  # noqa: E402
    proportions_differ,
    score_reference,
    score_samples,
)
from kimi3.model import Kimi3ForCausalLM  # noqa: E402

#: Prompts are split by what they test.  Code prompts feed the parser; prose
#: prompts feed only the English rate, since asking ``ast`` to accept a sentence
#: would measure the prompt rather than the model.
CODE_PROMPTS = ("def ", "class ", "    return ", "import ", "from ", "    if ")
PROSE_PROMPTS = ("The ", "This module ", "When the ")


@torch.no_grad()
def generate_many(model, tok, prompts, *, n_each: int, max_new: int, device, seed: int = 0):
    """``{prompt#i: continuation}`` -- distinct samples per prompt via the seed.

    Sampling is stochastic, so repeated draws from one prompt are independent
    evidence; the seed advances per draw so a rate over ``n_each`` samples is not
    one sample counted repeatedly.
    """
    model.eval()
    out: dict[str, str] = {}
    for p in prompts:
        ids = torch.tensor([tok.encode(p)], dtype=torch.long, device=device)
        for i in range(n_each):
            torch.manual_seed(seed + i)
            gen = model.generate(ids, max_new_tokens=max_new, temperature=0.8, top_p=0.95)
            out[f"{p}#{i}"] = tok.decode(gen[0].tolist())
    model.train()
    return out


def reference_lines(shards: Path, tok, *, n_seq: int = 400) -> list[str]:
    """Decode held-out sequences into lines -- the ceiling under the same scorers."""
    ds = PackedDataset.from_shards(shards / "holdout")
    take = min(n_seq, len(ds))
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:take]
    lines: list[str] = []
    for row in ds.input_ids[idx]:
        lines.extend(tok.decode(row.tolist()).split("\n"))
    return [ln for ln in lines if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/extended/model.pt")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--config", default="configs/k3_nano.yaml")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-each", type=int, default=16, help="samples per prompt")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="write JSON here as well as stdout")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = load_config(args.config)
    data = replace(cfg.train.data, seq_len=args.seq_len)
    cfg = replace(cfg, train=replace(cfg.train, data=data,
                                     curriculum=tuple(args.seq_len + i for i in range(4))))

    tok = ByteTokenizer(512)
    model = Kimi3ForCausalLM(cfg).to(device)
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(blob["model"])

    samples = generate_many(
        model, tok, CODE_PROMPTS + PROSE_PROMPTS,
        n_each=args.n_each, max_new=args.max_new, device=device,
    )
    model_score = score_samples(samples, code_prefixes=CODE_PROMPTS)
    ref_score = score_reference(reference_lines(Path(args.shards), tok))

    report = {
        "checkpoint": str(args.ckpt),
        "steps": blob.get("steps"),
        # Sampling is stochastic and CPU and CUDA draw from different RNG streams,
        # so two runs of this script on one checkpoint are independent samples, not
        # a reproduction.  Recording the device is what makes a disagreement
        # diagnosable instead of mysterious -- an earlier CUDA run scored 0.8542
        # where CPU scored 0.7042, and neither report said which was which.
        "device": str(device),
        "n_each": args.n_each,
        "temperature": 0.8,
        "top_p": 0.95,
        "max_new": args.max_new,
        "n_samples": len(samples),
        "model": model_score.as_dict(),
        "corpus_reference": ref_score.as_dict(),
        "fraction_of_ceiling": {
            "python": round(model_score.python_rate / ref_score.python_rate, 4)
            if ref_score.python_rate else None,
            "english": round(model_score.english_rate / ref_score.english_rate, 4)
            if ref_score.english_rate else None,
        },
        # A ratio alone invites reading a sampling wobble as progress.  ``differ:
        # false`` here means the samples cannot resolve the gap, *not* that the
        # model matches the corpus -- read it with the interval, not instead of it.
        "vs_ceiling": proportions_differ(
            (model_score.python_valid, model_score.python_total),
            (ref_score.python_valid, ref_score.python_total),
        ),
        "examples": {k: v.split("\n")[0] for k, v in list(samples.items())[:8]},
    }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
