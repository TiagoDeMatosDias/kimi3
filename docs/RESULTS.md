# Measured gate results

Every number here was produced by the commands shown, on the development
machine: 22 CPU cores, 30 GB RAM, and an RTX 500 Ada with ~950 MB free (another
process held the rest). The machine was under heavy load throughout, so timing
figures are indicative; correctness figures are not affected.

Reproduce everything with `scripts/verify.sh`.

## Phase 0 — configuration reconstruction

`python3 scripts/count_params.py configs/k3_2p8t.yaml --check`

| Quantity | Counter | Paper (Table 1) | Error |
|---|---|---|---|
| Total parameters | 2.778 T | 2.78 T | **0.064 %** |
| Activated per token | 104.108 B | 104.2 B | **0.088 %** |
| Vision tower | 400.863 M | 401 M | **0.034 %** |
| Layers | 93 (69 KDA + 24 MLA) | 93 (69 + 24) | exact |
| AttnRes blocks | 8 of 12 layers, 9 sources with the embedding | same | exact |

Routed experts account for 98.63 % of the total, which is why the reconstruction
is tight: Table 1 pins that part exactly, leaving the inferred attention shapes
(documented in `AMBIGUITIES.md`) to account for well under 1 %.

The counter is validated against a real build, not just against itself:
`test_model.py::test_analytic_count_matches_the_built_model` constructs the nano
model and compares — the analytic figure and the actual `nn.Module` parameter
count agree to **4 decimal places** (ratio 1.0000).

## Phase 1 — core modules

| Gate | Result |
|---|---|
| KDA chunkwise ≡ recurrence (fp64, chunk ∈ {1,2,4,8,16,32,64}) | **6.7e-16** max abs error |
| Same, with an initial state | 5.6e-16 |
| Same, with document resets at chunk-interior and boundary positions | **4.4e-16** |
| Token-at-a-time decoding ≡ parallel forward | 4.4e-16 |
| Chunkwise in fp32 at the safe tile vs fp64 recurrence | rel 1.4e-6 |
| Decay bound `α ∈ [e⁻⁵, 1)` under extreme inputs | holds |
| `1/Γ` over a 16-token tile | 5.54e34 < BF16 max 3.39e38 ✓ |
| The same over a 64-token chunk | 1.86e139 > BF16 max ✗ (why the tile exists) |
| Block AttnRes ≡ the Eq. 10 oracle | 1e-6 |
| Block size 1 recovers the full Eq. 8–9 form | exact |
| `‖SiTU-GLU‖∞ ≤ β₁β₂ = 100`, including at 1e30 | holds |
| SiTU-GLU vs SwiGLU near the origin | rel < 1e-3 for \|z\| < 0.1 |
| Stable LatentMoE ≡ an independent Eq. 11 transcription | 1e-5 |
| RMSNorm-before-up scale invariance | ratio **1.000** with, **50.0** without |

### Quantile Balancing

Measured on 4096 tokens with deliberately skewed routing:

| Experts | Initial max/min load | After 1 update | After 10 |
|---|---|---|---|
| 16 (top-2) | **52.7×** | 1.86× | 1.09× |
| 896 (top-16) | **358.7×** | 1.58× | 1.10× |

One update does most of the work — the paper's "equilibrates within a few update
steps even for nearly 10³ experts". Convergence is monotone thereafter and
continues slowly (1.028× at 50 iterations, 1.014× at 200).

The residual is not a bug and not the histogram's bin width: it survives with
exact quantiles and 200 k tokens. It comes from a tie cluster the paper's own
derivation excludes — for every token, the expert that *is* the cutoff has margin
exactly `b_j`, and Eq. 14 states its result "assuming no ties". Under fixed
cutoffs the expert-side quantile hits the target load exactly for the experts away
from their own tie cluster, and never overshoots
(`test_router_qb.py::test_exact_target_load_under_fixed_cutoffs`).

The histogram estimator agrees with the exact quantile to within 1.5 bin widths,
as appendix D's bound requires.

## Phase 2 — model and training

`bash scripts/train_nano.sh` — 400 steps, 19.8 M parameters, CPU, seq 512, batch 4.

| Metric | Start | End |
|---|---|---|
| Loss | 8.13 | **0.251** |
| Smoothed loss (window 20) | 7.31 | **0.321** |
| LM loss | 6.243 = ln(512) | 0.35 |
| MTP loss | 6.276 | 0.355 |
| MoE balance (max/mean) | 1.68 | 1.26 |
| KDA `α` mean | 0.9900 | 0.9792 |

Two observations. The initial LM loss is **6.2426**, and `ln(512) =
6.2383` — the model starts exactly at the uniform-distribution entropy, which is
what a correctly initialised network should do. And KDA's mean retention factor
drifts steadily downward from its initialisation, so the lower-bounded decay is
being *learned*, not sitting inert at its initial value.

Other Phase 2 gates: gradient checkpointing on/off give identical gradients
(atol 1e-5); seeded runs are bit-identical; incremental decoding through the KDA
and MLA caches reproduces the parallel forward; a packed document produces the
same logits as when run alone (document isolation, end to end).

### Per-Head Muon

With head momenta spanning four orders of magnitude:

| | Update magnitude spread across heads |
|---|---|
| Whole-matrix Newton–Schulz | **36×** |
| Per-head Newton–Schulz | **1.10×** |

The smallest head's largest singular value after whole-matrix orthogonalisation
is 0.07 — far from orthogonal, exactly the "insufficiently normalised" failure
section 2.5 describes.

Note on Newton–Schulz itself: the quintic iteration converges to singular values
in [0.68, 1.13], not to exactly 1. It collapses a condition number of 1000 to
**1.66** in five steps. That is by design and is all Muon needs.

## Phase 3 — Triton kernel

`python3 scripts/bench_kda.py`

| Shape | Rel. error vs fp32 reference | Cosine | Speedup |
|---|---|---|---|
| b1 h2 t256 d32 | 5.13e-04 | 1.000000 | 1.34× |
| b1 h4 t1024 d64 | 7.58e-04 | 1.000000 | 1.08× |
| b1 h4 t4096 d64 | 6.51e-04 | 1.000000 | 1.15× |

Parity passes the 2e-2 / 0.999 gate with three orders of magnitude to spare. The
speedup is modest and honestly reported: the token-parallel stage is fused, but
the head-parallel recurrence still runs as a PyTorch loop over chunks, and the
GPU was both tiny and contended. The kernel is an optimisation of a reference
that is always correct; the fallback path is tested by forcing it.

## Phase 4 — MoonViT-V2

| Gate | Result |
|---|---|
| Built parameter count | **400.9 M** vs paper 401 M |
| Bias terms in linear/attention projections | **zero** |
| LayerNorm modules | zero (RMSNorm throughout) |
| Video vs image parameter count | identical (fully shared) |
| Pixel shuffle round trip | exact |
| Token reduction from 2×2 shuffle | exactly 4× |
| 3584×3584 input | 16 384 tokens, 1.6 % of the 1M window |

## Phase 5 — distributed

Single-process algorithmic gates (`tests/test_parallel.py`, `test_parallel_infra.py`):

| Gate | Result |
|---|---|
| KCP prefix-state reconstruction, world ∈ {1,2,4,8} | exact to **1e-9** |
| Naive additive context parallelism (the control) | **wrong by > 10 %** — why KCP exists |
| KCP with document boundaries | exact |
| KCP communication volume | independent of sequence length |
| MoonEP balance, 200 randomised skewed routings | 200/200 perfectly balanced |
| MoonEP redundant experts ≤ ⌈E/R⌉ | 200/200 within the appendix E bound |
| MoonEP planner moves | ≤ R−1 in every trial |
| Adversarial all-to-one routing | balanced, 1 redundant copy |
| Block-wise FP8 round trip | 3.5 % relative error |
| Block-wise vs per-tensor on skewed channels | block-wise strictly better |
| MXFP4 level set | every value on an E2M1 magnitude × E8M0 scale |
| Straight-through gradients | pass through exactly |

Multi-process parity (`torchrun`):

| Gate | Result |
|---|---|
| KCP, 4 ranks, with mid-rank and on-boundary document starts | **4.86e-16** max output error |
| MoonEP, 4 ranks, 64 skewed trials | all balanced at exactly 512 tokens/rank; worst redundant 3 ≤ capacity 16 |
| P2P Muon, 2 ranks | parity to 1e-5; peak buffer **2.0× smaller** than all-gather |

## Phase 6 — context curriculum

Four stages 8K → 64K → 256K → 1M, with the last two in cooldown. The long stages
take under 25 % of the step budget. The context-parallel degree rises with the
stage so the per-rank sequence stays ≤ 8K. **No positional parameter changes at a
transition** — asserted directly, since there are none to change.

## Phase 7 — post-training

| Gate | Result |
|---|---|
| XTML round trip (parallel indexed tool calls, think channel, dynamic tool declaration, JSON fallback) | byte-exact |
| Code with newlines and JSON-looking text as a tool argument | verbatim, unescaped |
| Structural boundaries `[open]` `[sep]` `[close]` `[end_of_msg]` | **one token each** |
| Zone ordering keeps history cacheable | > 80 % of the stream unchanged by a one-shot option edit |
| Preserved thinking | empty think channel retained |
| Partial rollout | a completed prompt group dispatches while a straggler runs on |
| Staleness regulariser | bounded per token under a wildly off-policy token |
| Nine domain × effort experts | 3 × 3 |
| Budget override | over-budget correct answers get −1 |
| GRM verbosity cap | a 33× longer answer loses despite a better rubric score |
| MOPD reward (Eq. 15) | clipped log-ratio, zero when student matches teacher, no gradient |
| Sandbox pause accounting | 98 % paused fraction representable |
| Incremental checkpoints | only dirtied pages stored |

## Phase 8 — serving

| Gate | Result |
|---|---|
| Both cache kinds share one pool and one free list | pages normalised to one size |
| Head-contiguous layout | each head's byte stream extractable independently |
| Prefix hit at 2560 tokens inside a 6144-token physical block | matched, resumed from 2560 (Figure 12's example) |
| Hit requires a KDA checkpoint | enforced |
| Checkpoint must exist in **every** KDA group | enforced; eviction is atomic across siblings |
| Blocks whose GPU copy has not landed | excluded from matching |
| Speculative state rebuild from cached projections | exact to 1e-12 for every acceptance length |
| Projection cache vs state snapshots | > 20× smaller at the paper's shapes |
| `W_E3 = [0 0 I]` initialisation | fused representation ≡ the high-level feature |
| LK loss | ≡ negative log acceptance rate; zero for a perfect draft |

## Phase 9 — generation quality

`pytest tests/test_sample_quality.py` (23 gates), driven by
`scripts/score_samples.py`.

The corpus pipeline's acceptance gate asks for samples that are "recognisable Python and English
rather than Markov soup" — a judgement, not a measurement, until it is scored.
`kimi3/eval/sample_quality.py` hands generated lines to the CPython parser and
scores dictionary word rate, and runs the identical scorers on **real held-out
corpus text** so a model rate has a ceiling to be read against.

| Gate | Result |
|---|---|
| Indented lines are not scored as syntax errors | ✓ — `ast.parse` raises `IndentationError` on every method; without dedenting, the corpus ceiling reads 0.31 instead of 0.818 |
| Scope is not checked, deliberately | ✓ pinned: `ast.parse("return x")` succeeds where `compile` fails |
| Word rate cannot separate soup from code | ✓ grammar-free real words score > 0.95 and fail the parser |
| Random-letter floor, measured not assumed | 0.043 uniform, 0.081 letter-frequency-matched |
| Wilson interval stays inside [0, 1] | ✓ the normal approximation gives −0.005 at 3/72 |
| Interval narrows as evidence grows | ✓ |
| Trajectory separates where it should | ✓ z = 9.05 vs soup, 2.74 across 1,400→2,200 |
| Ceiling comparison reported as underpowered | ✓ pinned — `differ: false` must not read as "equal" |

Nano trained on the real corpus, held-out loss and parser validity:
`6.2726 → 0.8434` and `0.1389 → 0.7021` over 3,000 steps, against a corpus ceiling
of 0.8182 — **86 % of what the training data itself supports**, and significantly
below it (z = −2.23 over 480 generations). An earlier 48-sample estimate put the
model *above* the ceiling at 0.8542; ten times the samples reversed it, and CPU and
CUDA high-n runs agree to z = 0.10, so it was sample size rather than device. The full trajectory and the
pre-registered decision rule live with the corpus pipeline, which is not part of
this repository.

## Test suite

318 tests across 20 files, plus 3 multi-process gates. Runtime is dominated by
the fp64 KDA equivalence sweeps and the nano forward/backward passes.
