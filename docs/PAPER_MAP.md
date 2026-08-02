# Paper → code map

Every section of arXiv:2607.24653v1 that describes a mechanism, and where it is
implemented. This is the audit trail for "faithful to the paper".

## 2 Model Architecture

| Paper | Code | Gate |
|---|---|---|
| 2.1 Hybrid attention, 3:1 + trailing global | `kimi3/config.py::ModelConfig.layer_schedule`, `kimi3/model.py` | `test_model.py::test_layer_schedule_is_three_to_one_plus_a_trailing_global` |
| 2.1.1 KDA recurrence (Eq. 1–2) | `kimi3/modules/kda_ref.py::kda_recurrent`, `kimi3/modules/kda.py` | `test_kda.py::test_chunkwise_equals_recurrence` |
| 2.1.1 Chunkwise form + UT transform (Eq. 3–4) | `kimi3/modules/kda_ref.py::kda_chunkwise` | same, rtol 1e-9 |
| 2.1.1 Lower-bounded decay (Eq. 5) | `kimi3/modules/kda.py::KimiDeltaAttention.log_decay` | `test_kda.py::test_decay_is_lower_bounded`, `test_tile_reciprocal_fits_bf16` |
| 2.1.1 Full-rank output gate (Eq. 6) | `kimi3/modules/kda.py` (`o_norm` + `g_proj`) | `test_kda.py::test_module_forward_shapes_and_cache` |
| 2.1.2 Gated MLA, NoPE, FP32 attention output (Eq. 7) | `kimi3/modules/mla.py` | `test_mla.py::test_no_positional_parameters_exist` |
| 2.2 Attention Residuals (Eq. 8–9) | `kimi3/modules/attn_res.py` | `test_attn_res.py::test_block_size_one_recovers_the_full_form` |
| 2.2 Block AttnRes (Eq. 10) | `kimi3/modules/attn_res.py::AttentionResiduals` | `test_attn_res.py::test_block_form_matches_the_eq10_oracle` |
| 2.3 Stable LatentMoE (Eq. 11) | `kimi3/modules/moe.py::StableLatentMoE` | `test_moe.py::test_matches_an_independent_eq11_reference` |
| 2.3.1 Normalized LatentMoE | `kimi3/modules/moe.py` (`latent_norm`) | `test_moe.py::test_rmsnorm_before_up_projection_removes_scale_sensitivity` |
| 2.3.2 SiTU-GLU (Eq. 12, 18, 19) | `kimi3/modules/situ_glu.py` | `test_situ_glu.py` (12 gates) |
| 2.3.3 Quantile Balancing (Eq. 13–14) | `kimi3/modules/router_qb.py` | `test_router_qb.py::test_quantile_balancing_equalises_load` |
| 2.4 MoonViT-V2 | `kimi3/vision/moonvit.py` | `test_vision.py::test_parameter_count_matches_the_paper` — **not wired into the model**; see below |
| 2.5 Per-Head Muon | `kimi3/optim/muon.py` | `test_muon.py::test_per_head_equalises_update_scale_across_heads` |

## 3 Pre-Training

| Paper | Code | Gate |
|---|---|---|
| 3.1 Data pipeline, filtering, dedup | `kimi3/data/sources.py` | `test_config.py`, integration via nano run |
| 3.2 Cosine over WSD | `kimi3/optim/schedules.py` | — |
| 3.3 Training recipe, weight clipping, wd 0.1 | `kimi3/train/loop.py`, `kimi3/optim/muon.py::Muon._clip` | `test_muon.py::test_weight_clipping_bounds_growth` |
| 3.4 NoPE + 4-stage curriculum | `kimi3/data/curriculum.py`, `kimi3/eval/needle.py` | `test_curriculum.py` |
| 3.4 Long-context synthesis | `kimi3/data/curriculum.py::synthesize_long_context_document` | `test_curriculum.py::test_synthesised_documents_require_the_full_window` |

## 4 Post-Training

| Paper | Code | Gate |
|---|---|---|
| 4.1.1 SFT | `kimi3/posttrain/sft.py` | `test_posttrain.py::test_sft_supervises_only_the_assistant_turn` |
| 4.1.2 Partial rollout | `kimi3/posttrain/rl/partial_rollout.py` | `test_posttrain.py::test_stragglers_do_not_block_optimisation` |
| 4.1.2 Reasoning-effort budget, 9 experts | `kimi3/posttrain/rl/budget.py` | `test_posttrain.py::test_nine_experts`, `test_over_budget_overrides_the_task_reward` |
| 4.1.2 Agentic GRM | `kimi3/posttrain/rl/grm.py` | `test_posttrain.py::test_verbosity_cap_disqualifies_padded_answers` |
| 4.1.3 MOPD (Eq. 15) | `kimi3/posttrain/rl/mopd.py` | `test_posttrain.py::test_opd_reward_is_the_clipped_log_ratio` |
| 4.1.4 MXFP4/MXFP8 QAT | `kimi3/quant/mxfp.py`, `kimi3/modules/moe.py::GroupedExperts` | `test_qat.py::test_enabling_qat_changes_the_forward` — wired into the expert forward; expert weights MXFP4, activations MXFP8, master weights untouched |
| 4.1.4 EAGLE-3 draft, LK loss (Eq. 16) | `kimi3/serve/eagle3.py` | `test_serve.py::test_fusion_starts_as_the_high_level_feature` |
| App. F XTML | `kimi3/posttrain/xtml.py` | `test_xtml.py` (16 gates) |

## 5 Infrastructure

Read the status column before quoting anything from this table. Everything in
`kimi3/parallel/` is a gated library component; none of it is imported by
`kimi3/model.py` or `kimi3/train/loop.py`, and the pre-training entry point is
single-process. "Component" below means exactly that: correct against a reference,
tested, and not on the path any run in this repo takes.

That claim is checked, not asserted. `scripts/audit_reachability.py` walks the
import graph from the entry points that actually run — `kimi3.train.pretrain` and
the scripts, deliberately not the tests — and `tests/test_reachability.py` pins the
result in both directions: a newly uncalled module fails, and *wiring one up also
fails* until this table is updated. Prose about what calls what decays silently;
this file's own claim that the backbone had "an optional native vision pathway"
survived many readings and was false, which is why the check exists.

| Paper | Code | Gate | Status |
|---|---|---|---|
| 5.1.1 FlashKDA two-stage kernel | `kimi3/modules/kda_triton.py` | `bench_kda.py`, falls back to reference | in model, forward-only — declines any call needing gradients, so training never uses it |
| 5.1.2 KCP (Eq. 17) | `kimi3/parallel/kcp.py` | `tests/dist/test_kcp_dist.py`, `test_parallel.py` | component; real collectives, exercised under `torchrun` |
| 5.2 PP/EP/CP/DP mesh | `kimi3/parallel/groups.py` | — | component; rank arithmetic + `new_group` |
| 5.2.1 MoonEP + App. E bound | `kimi3/parallel/moonep.py` | `tests/dist/test_moonep_dist.py`, `test_parallel.py::test_plan_respects_the_appendix_e_bound` | component; planner and load sync are real, dispatch/combine is a local permutation — no `all_to_all` |
| 5.2.2 Activation manager, FP8 | `kimi3/parallel/activation_mgr.py`, `kimi3/quant/fp8_blockwise.py` | `test_parallel_infra.py` | component; FP8 numerics real, manager never instantiated outside tests |
| 5.2.2 Memory-efficient MoE gradient | `kimi3/parallel/activation_mgr.py::moe_permuted_prob_grad` | — | component |
| 5.2.2 Pipeline ZeRO-2 + CPU offload | `kimi3/parallel/zero.py` | `test_parallel_infra.py::test_gradient_offload_removes_gpu_bytes`, `::test_reduce_scatter_chunks_align_with_shard_ranges` | component; `accumulate` reduce-scatters, so each rank moves its own slice only |
| 5.2.2 Cache-based AttnRes comms | `kimi3/parallel/pipeline.py::AttnResCache` | `test_parallel_infra.py::test_attnres_cache_sends_only_new_blocks` | accounting only; `pipeline.py` never imports `torch.distributed` |
| 5.2.2 P2P Muon | `kimi3/optim/muon_p2p.py` | `tests/dist/test_muon_p2p_dist.py` | component; genuine `isend`/`irecv`, exercised under `torchrun` |
| 5.3.2 AgentENV sandboxes | `kimi3/posttrain/agentenv/sandbox.py` | `test_posttrain.py::test_paused_sandbox_consumes_nothing` | lifecycle state machine only; no execute method, no code execution |
| 5.4.1 Unified paged cache | `kimi3/serve/paged_cache.py` | `test_serve.py::test_both_cache_kinds_share_one_pool` | serving library; no config binding, no eviction |
| 5.4.1 KDA-aware prefix cache | `kimi3/serve/prefix_cache.py` | `test_serve.py::test_hit_at_an_arbitrary_hash_boundary_inside_a_physical_block` | serving library |
| 5.4.2 ReplaySSM decoding | `kimi3/serve/decode.py` | `test_serve.py::test_rebuilding_from_projections_is_exact` | serving library |

## Appendices

| Paper | Code |
|---|---|
| B SiTU-GLU bound and expansion | `kimi3/modules/situ_glu.py`, `test_situ_glu.py` |
| C QB from the balanced-assignment dual | `kimi3/modules/router_qb.py` |
| D Histogram quantile estimation | `kimi3/modules/router_qb.py::update_bias` |
| E MoonEP upper bound proof | `kimi3/parallel/moonep.py::plan_redundant_experts` |
| F XTML chat template | `kimi3/posttrain/xtml.py` |

## Not implemented

Deliberately out of scope, listed so the gaps are explicit rather than implied:

- Actually training a 2.8T model, or reproducing any benchmark score in §6.
- The proprietary data pipelines of §3.1 and §4.2 (knowledge-graph task synthesis,
  the in-house evaluation suites). The *structure* is present; the corpora are not.
- A hand-written fused **backward** for the Triton KDA kernel — the fused path is
  forward-only and falls back to the differentiable reference when gradients are
  required, which means training never reaches it.
- An assembled distributed trainer. The §5 components above are individually gated;
  `kimi3/train/pretrain.py` is single-process and imports none of them. Missing pieces
  in particular: the MoE all-to-all, p2p activation transfer between pipeline stages,
  and any multi-node launcher (no Slurm, Ray, or `--nnodes`).
- An SFT or RL **entry point**. `kimi3/posttrain/sft.py` and `kimi3/posttrain/rl/`
  provide losses, schedulers, and reward models as pure functions — no `main`, no CLI,
  no optimizer step. MXFP4/MXFP8 QAT is wired into the expert forward, but nothing
  enables it for you.
- The Firecracker microVM backend for AgentENV — the lifecycle contract is
  implemented against a local backend, with the paper's latency targets recorded
  as the contract a real backend must meet. That backend executes no code: the
  `Sandbox` protocol has no execute method, and the repo contains no `subprocess`,
  `exec`, or `os.system` call anywhere.
- MiniTriton, the nano-KPU chip design, and the other §7 case studies.
