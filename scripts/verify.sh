#!/usr/bin/env bash
# Every gate in one command.  CPU-only paths are exercised throughout, so this
# runs on a machine with no usable GPU.
set -uo pipefail
cd "$(dirname "$0")/.."

THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="$THREADS"
fail=0
run() { echo; echo "=== $1 ==="; shift; "$@" || fail=1; }

run "unit + equivalence gates" python3 -m pytest tests/ -q --ignore=tests/dist
# A green suite says nothing about whether the product calls the code it covers;
# this walks the import graph from the real entry points instead.
run "reachability audit"      python3 scripts/audit_reachability.py --report-only
run "paper Table 1 figures" python3 scripts/count_params.py configs/k3_2p8t.yaml --check

for cfg in k3_nano k3_micro k3_small; do
  run "config $cfg" python3 scripts/count_params.py "configs/$cfg.yaml"
done

if python3 -c "import torch.distributed as d; raise SystemExit(0 if d.is_available() else 1)"; then
  run "KCP parity (4 ranks)" env OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 \
      --master_port=29601 tests/dist/test_kcp_dist.py
  run "MoonEP balance (4 ranks)" env OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 \
      --master_port=29602 tests/dist/test_moonep_dist.py
  run "P2P Muon parity (2 ranks)" env OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 \
      --master_port=29603 tests/dist/test_muon_p2p_dist.py
else
  echo "torch.distributed unavailable; skipping multi-process gates"
fi

run "Triton KDA kernel" python3 scripts/bench_kda.py --quick

echo
if [ "$fail" -eq 0 ]; then echo "ALL GATES PASSED"; else echo "SOME GATES FAILED"; fi
exit "$fail"
