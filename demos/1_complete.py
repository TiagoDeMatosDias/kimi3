#!/usr/bin/env python3
"""Make the model write code.

    python3 demos/1_complete.py
    python3 demos/1_complete.py --prompt "class Config"
    python3 demos/1_complete.py --prompt "def " --temperature 1.2 --n 200
    python3 demos/1_complete.py --config configs/k3_nano.yaml \
        --checkpoint runs/nano/k3_nano.pt --device cuda --prompt "def "

What this is: a 19.8M-parameter model (8.7M active per token) that has seen
3,000 steps of Python and documentation. It continues text. It does **not**
follow instructions, answer questions, or hold a conversation -- there was no
instruction tuning, and at this size there would be nothing to tune. Asking it
"what does this function do?" gets you a plausible-looking continuation of that
question, not an answer.

It is also byte-level: the vocabulary is 512 symbols, so it had to learn that
``def`` is a word before it could learn what one looks like.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from _shared import complete, load

DEFAULT_PROMPTS = [
    "def ",
    "class ",
    "import ",
    "    return ",
    "    if ",
    "        self.",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", help="continue this instead of the default set")
    ap.add_argument("--checkpoint", default="3000")
    ap.add_argument(
        "--config", default=None,
        help="config the checkpoint was trained at (e.g. configs/k3_nano.yaml); "
             "defaults to the nano config",
    )
    ap.add_argument("--device", default=None,
                    help="cpu or cuda (default: cuda when available)")
    ap.add_argument("--n", type=int, default=90, help="tokens (bytes) to generate")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.checkpoint, device=device, config=args.config)
    prompts = [args.prompt] if args.prompt else DEFAULT_PROMPTS

    cfg_name = Path(args.config).stem if args.config else "nano"
    print(f"kimi3 {cfg_name} @ {args.checkpoint} | temperature {args.temperature}, "
          f"top_p {args.top_p}, seed {args.seed}, device {device}\n")

    for prompt in prompts:
        text = complete(model, tok, prompt, n=args.n, temperature=args.temperature,
                        top_p=args.top_p, seed=args.seed, device=device)
        print(f"\033[2m{'─' * 74}\033[0m")
        print(text.rstrip() or "(nothing)")
    print(f"\033[2m{'─' * 74}\033[0m")
    print("\nRaising --temperature makes it wilder; lowering it makes it repeat itself.")
    print("Try  --temperature 0.3  and  --temperature 1.3  on the same prompt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
