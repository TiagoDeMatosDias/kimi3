# Hardware, interconnect, and cost

What each rung of the ladder would take on real hardware. Every number here is produced
by a script in this repo, and the command that produces it is given alongside. Nothing
was measured on a cluster — these are the analytic budgets the code computes, which is
exactly why the commands are printed: rerun them rather than trusting the table.

## Per-rung requirements

Per-device memory is `estimate_memory` (`kimi3/config.py`) under each config's own
`pp × ep × cp` plan. The GPU floor is `scripts/cost_model.py`: BF16 weights plus an FP32
master copy plus one FP32 Muon momentum buffer (10 bytes/param), at 80 % usable HBM, on
H100 80 GB. GPU-hours assume 35 % MFU, the figure DeepSeek-V3's published run implies.

| Config | plan | per-device est. | min H100 (state floor) | GPU-hours | wall-clock |
|---|---|---|---|---|---|
| `k3_nano` | — | 0.30 GiB | CPU is fine | — | minutes |
| `k3_micro` | pp2 ep4 cp2 | 1.87 GiB | 1 | 26.5 | 0.14 d on 8 |
| `k3_small` | pp5 ep8 cp2 | 4.08 GiB | 3 | 2.87 K | 14.95 d on 8 |
| `k3_2p8t` | pp16 ep32 cp8 | 58.16 GiB | 435 | 7.64 M | 77.74 d on 4096 |

The 2.8 T column is the one worth reading twice. 58.16 GiB per device fits an 80 GB H100
with headroom, but only under that whole plan: 43.18 GiB of it is optimizer state, and it
is only that small because ZeRO-2 shards it and gradients are offloaded to CPU entirely.
The 435-GPU floor is state alone — it is not a cluster you could train on, because it
leaves nothing for activations, communication buffers, or the pipeline's in-flight
micro-batches.

Token budgets behind the GPU-hours: 20 B for micro, 300 B for small (both ~20 tokens per
parameter), 15 T for 2.8 T — frontier practice rather than a scaling law, since runs at
that size are compute-constrained.

At $1.54–3.08 per GPU-hour the 2.8 T run costs **$11.8 M – $23.5 M**, excluding data
acquisition and cleaning, failed runs and restarts, post-training RL (which for a
reasoning model of this class can exceed pre-training), the 51.2 M sandboxes of §5.3.2,
evaluation inference, storage, interconnect, and staff.

```bash
python3 scripts/count_params.py configs/k3_2p8t.yaml     # memory estimate
python3 scripts/cost_model.py --config configs/k3_2p8t.yaml --hardware h100
```

`cost_model.py` also knows `a100`, `h200`, `b200`, and `gb200`, and takes `--mfu`,
`--tokens`, `--price-range`, and `--clusters`.

## Interconnect

Two collectives dominate, and they want different parts of the network. Figures below are
for `k3_2p8t` at micro-batch 1, sequence 8192, `cp: 8`, `pp: 16` — so ~5.8 layers per
pipeline stage, of which ~4.3 are KDA.

**KDA context parallelism** exchanges the per-chunk state pair `(M, S̃)` in one
fixed-size all-gather: `b · h · (d_k² + d_k·d_v) · 4 bytes` per rank, which at 96 heads
and `d_k = d_v = 128` is **100.66 MB per KDA layer**, or roughly **433 MB per step per
rank** across a stage. The number that matters is not its size but its shape: it does not
contain the sequence length. Softmax context parallelism exchanges key–value blocks that
grow with context; KCP's cost at 1 M tokens is the same as at 8 K. That is the property
`KDAContextParallel.communication_volume` asserts, and it is what makes the 1 M stage of
the curriculum a compute problem rather than a bandwidth one.

**Expert dispatch** is the opposite: heavy, and proportional to tokens. At latent 3584 in
BF16 the payload is **117.44 MB per MoE layer each way**, dispatch and combine, or about
**1.35 GB per step per rank**. Routing in the latent rather than at full width is what
halves it — at d = 7168 the same exchange would be 234.88 MB per layer per direction.
This is a sizing figure, not a measurement: the all-to-all that would carry it is not
implemented, and MoonEP's dispatch/combine is currently a local permutation.

The practical read: EP traffic is the one that needs to stay inside an NVLink/NVSwitch
domain, and `ep: 32` at 2.8 T is chosen with that in mind; CP is cheap and constant and
can cross the slower fabric; PP sends activations at stage boundaries, plus the AttnRes
blocks a stage created — `AttnResCache` exists precisely so that this is incremental
rather than a resend of every block source. None of this has been measured on real
hardware in this repo.

## Long context

`ContextCurriculum` computes a `cp_degree` per stage from `max_tokens_per_rank: 8192`,
rising from 1 at the 8 K stage to 128 at 1 M, which is where the parallelism plan for a
long run should come from. Note that it is **advisory**: `Trainer.train` reads
`stage.seq_len` and resizes the dataset, and touches neither `cp_degree` nor the
activation policy. Likewise `estimate_memory` divides activations by `cp` analytically —
there is no runtime enforcement of any memory budget anywhere in the training loop.

At serving time the KV and KDA state share one `PagePool` (`kimi3/serve/paged_cache.py`),
one page per (request, layer) for KDA state and `tokens_per_page = 512` for MLA KV. Pool
size is a constructor argument — there is no config binding — and there is no eviction
policy: exhaustion raises `MemoryError("page pool exhausted")`. Refcounting and release
are implemented; LRU is not.

## Where quantization applies

| Format | Where | Stage | Status |
|---|---|---|---|
| Block-wise FP8 E4M3 activations | `kimi3/quant/fp8_blockwise.py` | pre-training | real numerics; reached via `ActivationManager` `Policy.FP8`, which the trainer never instantiates |
| MXFP4 (E2M1 + E8M0 scale, 32-element blocks) | `kimi3/quant/mxfp.py` | post-training | real fake-quant with a straight-through estimator; applied to expert **weights** |
| MXFP8 (E4M3 + E8M0) | `kimi3/quant/mxfp.py` | post-training | same, applied to expert **activations** |

`parallel.activation_policy: fp8` halves the activation term of the memory *estimate*; it
does not change what executes. QAT does: `apply_qat` sets `qat_enabled` on every
`GroupedExperts`, and the expert forward then quantizes weights to MXFP4 and activations
to MXFP8 while master weights stay in higher precision (`kimi3/modules/moe.py`, gated by
`tests/test_qat.py`). It is off by default and no training entry point enables it. The
standalone `MXFP4Linear` module has no callers.

## Launching

Training entry points, in full — `kimi3.train.pretrain` plus two experiment drivers,
`scripts/extend_training.py` (resumable continued nano training, one checkpoint and
held-out score per chunk) and the `scripts/p5_*.py` data-quality arms. All are
single-process:

```bash
# single-process pre-training, on the synthetic corpus
python3 -m kimi3.train.pretrain --config configs/k3_nano.yaml --steps 400
#   --device --seed --docs --out --log --seq-len --batch --threads
#   --no-checkpointing --no-curriculum --stage long

# on your own data: a directory of .txt/.md, a JSONL file, or both (repeatable)
python3 -m kimi3.train.pretrain --config configs/k3_nano.yaml \
    --text-dir corpus/wiki --jsonl corpus/code.jsonl --text-key content

# on pre-packed shards, skipping tokenisation and packing entirely
python3 -m kimi3.train.pretrain --config configs/k3_small.yaml --shards data/packed/

# resumable continued training; re-run to advance one chunk toward --target
python3 scripts/extend_training.py --shards data/packed --chunk 200 --target 3000
#   --seq-len --batch --pool --threads --out --device (auto picks CUDA only when
#   >1.5 GB is free, since an OOM mid-chunk loses the chunk)

# the three multi-process parity gates (single node, gloo)
torchrun --nproc_per_node=4 tests/dist/test_kcp_dist.py
torchrun --nproc_per_node=4 tests/dist/test_moonep_dist.py
torchrun --nproc_per_node=2 tests/dist/test_muon_p2p_dist.py
```

Shard sets carry their own `docids`, so document isolation survives the handoff rather
than being reconstructed; a shard `seq_len` that differs from the config's is re-chunked
on load. There is no multi-node launcher — no Slurm batch script, no Ray, no `--nnodes`
path — and no SFT or RL entry point; the post-training modules are libraries, not
runnable jobs. The
parity gates are the practical ceiling of what can be launched here, and they are worth
running at `k3_micro` before believing any larger plan: they compare against a
single-process reference, so a failure is a bug rather than a tuning problem.
