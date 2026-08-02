#!/usr/bin/env python3
"""Why the corpus is the whole game.

    python3 demos/3_data_matters.py

Two models. Identical architecture, identical optimizer, identical seed,
identical step count. The only difference is what they read.

* **filler** trained on procedurally generated text built from a ~40-word
  vocabulary -- grammatical English sentences that mean nothing.
* **real** trained on a curated corpus built from the system's own
  Python, manual pages and documentation.

The filler model learned its own distribution nearly perfectly: 0.4475 training
loss, better than the real model's 2.5925. It transferred *nothing*. Scored on
held-out real text it ends at 6.2787, marginally worse than where it started,
and `ln(512) = 6.238` is chance for a 512-symbol vocabulary. It is a fluent
model of a language nobody speaks.

That is the trap this demo exists to make concrete: **a falling loss curve
proves the optimizer works and says nothing about the model.**
"""

from __future__ import annotations

import argparse

from _shared import complete, head, load

from kimi3.eval.sample_quality import english_word_rate, python_signature_valid

ARMS = [
    ("filler-300", "synthetic filler", 0.4475, 6.2787),
    ("real-300", "curated real text", 2.5925, 1.9164),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="def ")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    print(f"both arms: 300 steps, same seed, same architecture. prompt {args.prompt!r}\n")
    print(f"{'arm':<20} {'train loss':>11} {'held-out':>10}")
    for _, label, train, held in ARMS:
        print(f"{label:<20} {train:>11.4f} {held:>10.4f}")
    print(f"{'chance':<20} {'':>11} {6.238:>10.4f}   ln(512)\n")

    for name, label, _, _ in ARMS:
        try:
            model, tok = load(name)
        except SystemExit as exc:
            print(f"{label}: {exc}")
            continue
        text = complete(model, tok, args.prompt, n=100, seed=args.seed)
        rate, n_words = english_word_rate(text)
        print(f"\033[1m{label}\033[0m")
        for line in head(text, 3).split("\n"):
            print(f"    {line}")
        print(f"    \033[2mparses as Python: {python_signature_valid(text)}"
              f"   dictionary-word rate: {rate:.3f} over {n_words} words\033[0m\n")

    print("Note the word rate, and distrust it. Over 480 generations the filler")
    print("model scores 0.9956 -- the single sample above is far too short to")
    print("read a rate off, which is itself the lesson --")
    print("higher than real Python source, which is full of identifiers and numerals.")
    print("Every token it emits is a real English word; none of it is code. A metric")
    print("that a degenerate model tops is not measuring quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
