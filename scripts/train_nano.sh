#!/usr/bin/env bash
# The Phase 2 gate: nano trains end to end and its loss falls.
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS="${STEPS:-400}"
OUT="${OUT:-runs/nano}"
mkdir -p "$OUT"

OMP_NUM_THREADS="${THREADS:-8}" python3 -m kimi3.train.pretrain \
  --config configs/k3_nano.yaml \
  --steps "$STEPS" --docs 600 \
  --seq-len 512 --batch 4 --threads "${THREADS:-8}" \
  --no-checkpointing --no-curriculum \
  --log "$OUT/metrics.jsonl" --out "$OUT/nano.pt"

python3 - "$OUT/metrics.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
first, last = rows[0], rows[-1]
print()
print(f"loss       {first['loss']:.4f} -> {last['loss']:.4f}")
print(f"smoothed   {first['loss_smoothed']:.4f} -> {last['loss_smoothed']:.4f}")
print(f"balance    {first.get('balance/max_over_mean', 0):.3f} -> "
      f"{last.get('balance/max_over_mean', 0):.3f}")
print(f"kda alpha  {first.get('kda/alpha_mean', 0):.4f} -> {last.get('kda/alpha_mean', 0):.4f}")
assert last['loss_smoothed'] < first['loss_smoothed'] / 2, "loss did not fall"
print("\nGATE PASSED")
PY
