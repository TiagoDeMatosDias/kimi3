# Scaling runbook

The property that makes "prove small, train large" real rather than aspirational:
**every rung of the ladder runs the same code**. Width, depth, expert count, and
parallelism degrees are configuration; nothing in `kimi3/` branches on scale.

## The ladder

| Config | Total | Activated | Shape | Purpose |
|---|---|---|---|---|
| `k3_nano` | 19.8 M | 8.7 M | d=256, 9 layers, 16 experts, top-2 | correctness proof; CPU or a small GPU |
| `k3_micro` | 999.8 M | 273.1 M | d=1024, 13 layers, 64 experts, top-8 | multi-process MoonEP/KCP/PP parity, 64K context |
| `k3_small` | 14.5 B | 2.0 B | d=2048, 25 layers, 128 experts, top-8 | first real multi-node run |
| `k3_2p8t` | 2.778 T | 104.1 B | d=7168, 93 layers, 896 experts, top-16 | the paper's configuration |

Check any of them without allocating anything:

```bash
python3 scripts/count_params.py configs/k3_small.yaml
```

The counter also prints forward FLOPs per token and a per-device memory estimate
under the config's parallelism plan. `docs/HARDWARE.md` turns those estimates into
cluster sizes, GPU-hours, cost, and per-collective communication volumes.

## Choosing the parallelism degrees

The mesh is `PP × EP × CP × DP` (see `kimi3/parallel/groups.py`; ranks are laid
out with EP fastest, since expert dispatch is the heaviest collective).

**Start from memory, not from intuition.** Run the counter and read the
`per-device memory estimate` block. Then:

1. **EP first.** Routed experts are 98.6 % of the parameters, so expert
   parallelism is what actually moves the memory needle. Pick `ep` so that
   `moe_params / ep` fits comfortably alongside optimizer state. MoonEP requires
   `n_routed % ep == 0`; at 896 experts that allows 8, 16, 32, 56, 64, 112, 128.
2. **PP second.** Pipeline stages divide everything that is left. Exact
   divisibility is not required — `partition_layers` splits 93 layers over 16
   stages as 6/6/6/6/6/6/6/6/6/6/6/6/6/5/5/5. Add virtual stages
   (`virtual_pipeline_stages: 2`) to shrink the pipeline bubble once
   `n_micro_batches` is comfortably larger than `pp`.
3. **CP last, driven by the curriculum.** Set `cp` so the per-rank sequence stays
   near 8K: the curriculum's `cp_degree` does exactly this, from 1 at the 8K
   stage to 128 at 1M. KCP's communication is a fixed-size all-gather of
   `(M, S̃)` regardless of sequence length, so raising `cp` costs compute
   partitioning, not bandwidth.
4. **DP is the remainder**, `world / (pp·ep·cp·tp)`. ZeRO-1 shards optimizer
   state across it; Pipeline ZeRO-2 additionally shards gradients and parks the
   shards in CPU memory.

Validate a candidate plan before burning cluster time:

```python
from kimi3.config import load_config, estimate_memory
cfg = load_config("configs/k3_2p8t.yaml")
print(estimate_memory(cfg, world_size=4096))
```

## Memory levers, in the order to reach for them

These are levers on the *plan*: they change what `estimate_memory` reports and they are
each gated by a test, but the single-process trainer consumes none of them — nothing in
`kimi3/parallel/` is imported by `kimi3/train/`. Treat this list as how to size a run,
not as switches that take effect in the current single-process trainer.

1. `parallel.activation_policy: recompute` — cheapest, always safe.
2. `parallel.activation_policy: fp8` — block-wise FP8 activations, ~2× on the
   activation set. Measure the loss delta; the paper uses this as the default.
3. `parallel.zero_stage: 2` with `offload_grads_to_cpu: true` — removes the full
   gradient set from GPU memory.
4. `parallel.muon_p2p: true` — removes the full-parameter buffer the naive
   all-gather Newton–Schulz would need. Strictly better; the only reason it is
   not always on is that it needs a real process group.
5. Remote activation offload across pipeline ranks
   (`kimi3/parallel/pipeline.py::activation_balance`) — levels the 1F1B warmup
   skew instead of sizing every rank for the worst case.

## Curriculum transitions

`ContextCurriculum` maps a step to its stage. At a transition three things
change and nothing else does:

- the sequence length of the batches,
- the context-parallel degree (`stage.cp_degree`),
- optionally the activation policy, as longer sequences shift the memory balance.

**No positional parameter is touched**, because there are none — K3 is NoPE
throughout. That is the whole point of the design, and
`test_curriculum.py::test_no_positional_parameters_change_at_a_transition`
asserts it.

## Moving between rungs

Changing rung is a config edit. What does *not* survive is the checkpoint: width,
depth, and expert count all change, so weights are not portable between rungs.
What is portable, and worth carrying:

- the **data pipeline** and tokenizer,
- the **hyperparameter shape** — cosine schedule, 1 % warmup, weight decay 0.1,
  the QB bin count,
- the **verification suite**: every gate in `scripts/verify.sh` is scale-free and
  should pass at every rung before a long run starts.

Before a multi-node run, confirm the distributed gates pass at `k3_micro` on a
single node first:

```bash
torchrun --nproc_per_node=4 tests/dist/test_kcp_dist.py
torchrun --nproc_per_node=4 tests/dist/test_moonep_dist.py
torchrun --nproc_per_node=2 tests/dist/test_muon_p2p_dist.py
```

These are parity checks against a single-process reference, so a failure means a
real bug rather than a tuning problem.

## What breaks first, and what it looks like

| Symptom | Likely cause | Where to look |
|---|---|---|
| Loss spikes early | KDA decay saturating at the floor | `kda/alpha_mean` in the metrics log; check `alpha_init` and `g_min` |
| Expert load drifts | QB histogram range too narrow | `balance/max_over_mean`; raise `moe.qb_bins` |
| OOM at a curriculum transition | `cp_degree` not raised with the stage | `ContextCurriculum.cp_degree`, `estimate_memory` |
| MoonEP planner raises | total assignments not divisible by ranks | `plan_redundant_experts` — this is deliberate; static shapes require it |
| Throughput collapses at long context | fell back to the PyTorch KDA path | `scripts/bench_kda.py`; check Triton availability |
