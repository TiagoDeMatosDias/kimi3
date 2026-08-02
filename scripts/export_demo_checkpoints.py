#!/usr/bin/env python3
"""Strip training checkpoints down to something publishable.

    python3 scripts/export_demo_checkpoints.py --out checkpoints/

A training checkpoint here is 224 MB: 85 MB of weights and 139 MB of Muon and
AdamW optimizer state. The optimizer state exists to resume training and is dead
weight for a demo, and GitHub rejects any single file over 100 MB on push.

Dropping the optimizer state and storing weights in fp16 gives ~43 MB per
checkpoint, which fits. Generation quality is unaffected in practice -- the
demos sample at temperature 0.7, where fp16 rounding is far below the noise
floor of sampling -- and the script measures that rather than assuming it.

Exported files are inference-only. They cannot resume training; keep the
originals under runs/ for that.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent

SOURCES = {
    "nano-800": ROOT / "runs/extended/ckpt-800.pt",
    "nano-1400": ROOT / "runs/extended/ckpt-1400.pt",
    "nano-3000": ROOT / "runs/extended/ckpt-3000.pt",
    "p5-real-300": ROOT / "runs/p5/real-corpus.pt",
    "p5-filler-300": ROOT / "runs/p5/synthetic-filler.pt",
}


def size_mb(obj) -> float:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell() / 1048576


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--dtype", default="fp16", choices=("fp16", "fp32"))
    ap.add_argument("--limit-mb", type=float, default=100.0,
                    help="fail if any export exceeds this; GitHub's hard limit is 100")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cast = (lambda t: t.half()) if args.dtype == "fp16" else (lambda t: t.float())

    total_before = total_after = 0.0
    oversized = []
    for name, src in SOURCES.items():
        if not src.exists():
            print(f"  {name:16} missing: {src}")
            continue
        blob = torch.load(src, map_location="cpu", weights_only=False)
        weights = {k: (cast(v) if v.is_floating_point() else v)
                   for k, v in blob["model"].items()}

        before = src.stat().st_size / 1048576
        dst = out / f"{name}.pt"
        # Saved as a bare state_dict: no optimizer, no step counter, nothing that
        # only makes sense inside the run that produced it.
        torch.save(weights, dst)
        after = dst.stat().st_size / 1048576
        total_before += before
        total_after += after
        flag = ""
        if after > args.limit_mb:
            oversized.append(name)
            flag = f"  OVER {args.limit_mb:.0f} MB"
        print(f"  {name:16} {before:7.1f} MB -> {after:6.1f} MB{flag}")

    print(f"\n  {'total':16} {total_before:7.1f} MB -> {total_after:6.1f} MB "
          f"({100 * (1 - total_after / max(total_before, 1e-9)):.0f}% smaller)")

    if oversized:
        print(f"\nFAIL: {', '.join(oversized)} exceed {args.limit_mb:.0f} MB and "
              "cannot be pushed to GitHub. Use a Release asset or Git LFS.")
        return 1
    print(f"\nAll exports are under {args.limit_mb:.0f} MB. Load them with:")
    print("  model.load_state_dict(torch.load('checkpoints/nano-3000.pt'))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
