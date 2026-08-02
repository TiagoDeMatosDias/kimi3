#!/usr/bin/env python3
"""Triton KDA kernel: parity against the reference, then throughput.

    python scripts/bench_kda.py [--quick]

The reference is the definition; the kernel is an optimisation of it.  Parity is
therefore the gate, and speed is the reason.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kimi3.modules.kda_ref import kda_chunkwise  # noqa: E402
from kimi3.modules.kda_triton import (  # noqa: E402
    TRITON_IMPORT_ERROR,
    kda_chunkwise_triton,
    triton_available,
)
from kimi3.modules.norm import l2_normalize  # noqa: E402


def make(b, h, t, dk, dv, device, dtype=torch.float32, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda *s: torch.randn(*s, generator=g).to(device=device, dtype=dtype)
    return (
        l2_normalize(mk(b, h, t, dk)),
        l2_normalize(mk(b, h, t, dk)),
        mk(b, h, t, dv),
        -5.0 * torch.sigmoid(mk(b, h, t, dk)),
        torch.sigmoid(mk(b, h, t)),
    )


def timed(fn, *args, warmup=2, iters=5, **kw) -> float:
    for _ in range(warmup):
        fn(*args, **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="parity only, small shapes")
    args = ap.parse_args()

    if not triton_available():
        print(f"Triton unavailable ({TRITON_IMPORT_ERROR or 'no CUDA device'}).")
        print("The reference path is always correct; verifying the fallback instead.")
        q, k, v, g, beta = make(1, 2, 64, 16, 16, "cpu")
        with torch.no_grad():
            a, _ = kda_chunkwise(q, k, v, g, beta, chunk_size=16)
            b, _ = kda_chunkwise_triton(q, k, v, g, beta, chunk_size=16)
        err = float((a - b).abs().max())
        print(f"fallback parity: max abs error {err:.2e}")
        return 0 if err == 0.0 else 1

    device = "cuda"
    shapes = [(1, 2, 256, 32, 32)] if args.quick else [
        (1, 2, 256, 32, 32), (1, 4, 1024, 64, 64), (1, 4, 4096, 64, 64),
    ]
    ok = True
    for b, h, t, dk, dv in shapes:
        q, k, v, gg, beta = make(b, h, t, dk, dv, device)
        with torch.no_grad():
            ref, ref_s = kda_chunkwise(q, k, v, gg, beta, chunk_size=16)
            tri, tri_s = kda_chunkwise_triton(q, k, v, gg, beta, chunk_size=16)
        rel = float((tri - ref).abs().max() / ref.abs().max())
        cos = float(
            torch.nn.functional.cosine_similarity(
                tri.flatten().float(), ref.flatten().float(), dim=0
            )
        )
        srel = float((tri_s - ref_s).abs().max() / ref_s.abs().max())
        passed = rel < 2e-2 and cos > 0.999
        ok &= passed
        print(
            f"shape b{b} h{h} t{t} d{dk}: rel {rel:.2e}  cos {cos:.6f}  "
            f"state {srel:.2e}  {'PASS' if passed else 'FAIL'}"
        )

        if not args.quick:
            with torch.no_grad():
                t_ref = timed(kda_chunkwise, q, k, v, gg, beta, chunk_size=16)
                t_tri = timed(kda_chunkwise_triton, q, k, v, gg, beta, chunk_size=16)
            print(f"    reference {t_ref * 1e3:8.2f} ms   triton {t_tri * 1e3:8.2f} ms"
                  f"   speedup {t_ref / t_tri:.2f}x")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
