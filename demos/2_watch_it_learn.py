#!/usr/bin/env python3
"""The same prompt, at three points in training.

    python3 demos/2_watch_it_learn.py

Nothing changes between these three rows except how long the model trained.
Same architecture, same data, same prompt, same seed. At 800 steps it emits
Python-shaped noise; by 3,000 it writes signatures that the CPython parser
accepts.

Held-out loss over the same span: 1.2677 -> 1.0541 -> 0.8434.

The parser verdict beside each line is the honest measure. "Looks like Python"
is an opinion; "``ast.parse`` accepts it" is not, and it was the difference
between claiming this worked and knowing it did.
"""

from __future__ import annotations

import argparse

from _shared import complete, head, load

from kimi3.eval.sample_quality import python_signature_valid

STAGES = [("800", 1.2677), ("1400", 1.0541), ("3000", 0.8434)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="def ")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    print(f"prompt: {args.prompt!r}\n")
    for steps, loss in STAGES:
        try:
            model, tok = load(steps)
        except SystemExit as exc:
            print(f"{steps:>5} steps  — {exc}")
            continue
        text = complete(model, tok, args.prompt, n=100, seed=args.seed)
        first = text.split("\n")[0]
        mark = "\033[32mparses\033[0m" if python_signature_valid(text) else "\033[31mfails \033[0m"
        print(f"\033[1m{steps:>5} steps\033[0m  held-out {loss:.4f}   [{mark}]")
        for line in head(text, 3).split("\n"):
            print(f"              {line}")
        print()

    print("Measured properly over 480 generations, not the six lines above:")
    print("  parser validity 0.1389 (300 steps) -> 0.7021 (3,000 steps)")
    print("  the corpus itself scores 0.8182, so this reaches 86 % of its own ceiling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
