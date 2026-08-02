"""Phase 5 gates for the memory and scheduling infrastructure (section 5.2.2)."""

from __future__ import annotations

import pytest
import torch

from kimi3.parallel.activation_mgr import ActivationManager, Policy
from kimi3.parallel.pipeline import (
    AttnResCache,
    activation_balance,
    one_f_one_b_schedule,
    partition_layers,
)
from kimi3.parallel.zero import ShardedGradients, shard_ranges
from kimi3.quant.fp8_blockwise import quantization_error, quantize_blockwise
from kimi3.quant.mxfp import mxfp4_quantize, mxfp8_quantize


# --- block-wise FP8 ---------------------------------------------------------


def test_blockwise_fp8_round_trip_is_accurate() -> None:
    torch.manual_seed(0)
    x = torch.randn(64, 512)
    assert quantization_error(x, block_size=128) < 0.05


def test_blockwise_beats_per_tensor_scaling_on_skewed_channels() -> None:
    """Why block-wise: one outlier channel would otherwise crush every other
    channel's resolution."""
    torch.manual_seed(0)
    x = torch.randn(32, 512)
    x[:, 0] *= 10_000                       # a single wild channel
    fine = quantization_error(x, block_size=32)
    coarse = quantization_error(x, block_size=512)   # effectively per-tensor
    assert fine < coarse


def test_fp8_halves_the_footprint() -> None:
    x = torch.randn(128, 512, dtype=torch.bfloat16)
    q = quantize_blockwise(x, 128)
    assert q.nbytes() < x.numel() * x.element_size()


# --- MXFP4 / MXFP8 ----------------------------------------------------------


def test_mxfp4_is_coarser_than_mxfp8() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 256)
    err4 = float((mxfp4_quantize(x) - x).norm() / x.norm())
    err8 = float((mxfp8_quantize(x) - x).norm() / x.norm())
    assert err8 < err4
    assert err4 < 0.25


def test_mxfp4_uses_the_e2m1_level_set() -> None:
    """Every value must land on a representable FP4 magnitude times the block's
    shared power-of-two scale."""
    torch.manual_seed(0)
    x = torch.randn(1, 32)
    q = mxfp4_quantize(x)
    scale = q.abs().max() / 6.0
    ratios = (q.abs() / scale).flatten()
    allowed = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for r in ratios:
        assert torch.isclose(allowed, r, atol=1e-4).any(), float(r)


def test_fake_quant_passes_gradients_through() -> None:
    """Straight-through estimation is what makes it *aware* training."""
    from kimi3.quant.mxfp import fake_quant

    x = torch.randn(4, 32, requires_grad=True)
    fake_quant(x, mxfp4_quantize).sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.ones_like(x))


# --- ZeRO -------------------------------------------------------------------


def test_shard_ranges_tile_the_parameter() -> None:
    rngs = shard_ranges(1000, 8)
    assert rngs[0][0] == 0 and rngs[-1][1] == 1000
    for (a, b), (c, _) in zip(rngs, rngs[1:]):
        assert b == c
    assert sum(b - a for a, b in rngs) == 1000


def test_sharded_gradients_reconstruct_the_full_gradient() -> None:
    torch.manual_seed(0)
    params = [torch.nn.Parameter(torch.randn(7, 5)), torch.nn.Parameter(torch.randn(11))]
    want = []
    for p in params:
        p.grad = torch.randn_like(p)
        want.append(p.grad.clone())

    sharded = ShardedGradients(params, world=1, rank=0, offload_to_cpu=True)
    sharded.accumulate()
    assert all(p.grad is None for p in params), "GPU gradients must be released"
    for i, p in enumerate(params):
        assert torch.allclose(sharded.materialise(i), want[i], atol=1e-6)


def test_reduce_scatter_chunks_align_with_shard_ranges() -> None:
    """``accumulate`` folds reduce-scatter output straight into the CPU shard, so
    the two splits have to agree.  A mismatch would not raise -- it would fold
    another rank's elements into this rank's gradient."""
    for numel, world in ((1000, 8), (10, 4), (7, 7), (13, 5), (1, 3)):
        rngs = shard_ranges(numel, world)
        per = (numel + (-numel) % world) // world  # reduce_scatter_grads' chunk width
        for rank, (lo, hi) in enumerate(rngs):
            if hi == lo:
                continue  # rank owns nothing; it drops the whole padded chunk
            assert lo == rank * per, f"rank {rank} of {numel}/{world} starts at {lo}"
            assert hi - lo <= per


def test_gradient_offload_removes_gpu_bytes() -> None:
    params = [torch.nn.Parameter(torch.randn(100, 100))]
    sharded = ShardedGradients(params, world=4, rank=0, offload_to_cpu=True)
    assert sharded.gpu_bytes_saved() == 100 * 100 * 4
    assert all(s.device.type == "cpu" for s in sharded.shards)


# --- pipeline ---------------------------------------------------------------


def test_partition_handles_indivisible_layer_counts() -> None:
    """93 layers over 16 stages: some stages simply get one more layer."""
    chunks = partition_layers(93, pp=16)
    assert len(chunks) == 16
    assert sum(len(c) for c in chunks) == 93
    assert max(len(c) for c in chunks) - min(len(c) for c in chunks) <= 1
    assert [i for c in chunks for i in c] == list(range(93))


def test_partition_supports_virtual_stages() -> None:
    chunks = partition_layers(24, pp=4, virtual_stages=2)
    assert len(chunks) == 8
    assert all(len(c) == 3 for c in chunks)


def test_partition_rejects_too_many_chunks() -> None:
    with pytest.raises(ValueError):
        partition_layers(4, pp=8)


def test_1f1b_warmup_shrinks_down_the_pipeline() -> None:
    """Early stages hold more in-flight micro-batches: the skew the remote
    activation offload exists to level."""
    warmups = [
        sum(1 for kind, _, _ in one_f_one_b_schedule(s, 4, 8).steps[:4] if kind == "forward")
        for s in range(4)
    ]
    assert warmups == sorted(warmups, reverse=True)


def test_1f1b_runs_every_micro_batch_once() -> None:
    sched = one_f_one_b_schedule(1, 4, 8)
    fwd = [m for kind, m, _ in sched.steps if kind == "forward"]
    bwd = [m for kind, m, _ in sched.steps if kind == "backward"]
    assert sorted(fwd) == list(range(8))
    assert sorted(bwd) == list(range(8))


def test_attnres_cache_sends_only_new_blocks() -> None:
    """The whole point of cache-based AttnRes communication."""
    cache = AttnResCache()
    upstream = [torch.randn(2, 4, 8) for _ in range(3)]
    cache.receive(0, upstream)
    cache.append(0, torch.randn(2, 4, 8))
    cache.append(0, torch.randn(2, 4, 8))

    new = cache.outgoing(0, n_already_sent=3)
    assert len(new) == 2, "only locally generated blocks should cross the boundary"
    assert cache.bytes_transferred == sum(t.numel() * t.element_size() for t in new)


def test_attnres_cache_releases_on_retire() -> None:
    cache = AttnResCache()
    cache.receive(0, [torch.randn(4, 4)])
    cache.receive(1, [torch.randn(4, 4)])
    assert cache.resident_bytes() > 0
    cache.retire(0)
    cache.retire(1)
    assert cache.resident_bytes() == 0


def test_activation_balance_levels_the_skew() -> None:
    moves = activation_balance([8, 6, 4, 2], capacity=5)
    loads = [8, 6, 4, 2]
    for src, dst, n in moves:
        loads[src] -= n
        loads[dst] += n
    assert max(loads) <= 5
    assert sum(loads) == 20


# --- activation manager -----------------------------------------------------


def test_policies_are_declared_not_hardcoded() -> None:
    mgr = ActivationManager()
    mgr.annotate("attn.out", Policy.FP8)
    mgr.annotate("mlp.hidden", Policy.OFFLOAD)
    mgr.annotate("elementwise", Policy.RECOMPUTE)

    x = torch.randn(8, 256)
    mgr.save("attn.out", x)
    mgr.save("mlp.hidden", x)
    mgr.save("elementwise", x, recompute_fn=lambda: x)
    mgr.save("plain", x)

    assert mgr.saved["attn.out"].policy is Policy.FP8
    assert mgr.saved["mlp.hidden"].bytes_on_gpu() == 0
    assert mgr.saved["elementwise"].bytes_on_gpu() == 0
    assert mgr.saved["plain"].bytes_on_gpu() == x.numel() * x.element_size()


def test_every_policy_restores_the_tensor() -> None:
    x = torch.randn(4, 128)
    for policy in Policy:
        mgr = ActivationManager()
        mgr.annotate("t", policy)
        mgr.save("t", x, recompute_fn=lambda: x)
        restored = mgr.restore("t")
        assert restored.shape == x.shape
        tol = 0.1 if policy is Policy.FP8 else 1e-6
        assert float((restored - x).abs().max()) < tol, policy


def test_recompute_requires_a_function() -> None:
    mgr = ActivationManager()
    mgr.annotate("t", Policy.RECOMPUTE)
    with pytest.raises(ValueError, match="recompute"):
        mgr.save("t", torch.randn(2, 2))


def test_manager_reports_the_memory_reduction() -> None:
    mgr = ActivationManager(default_policy=Policy.FP8)
    for i in range(4):
        mgr.save(f"t{i}", torch.randn(32, 512))
    report = mgr.report()
    assert report["gpu_bytes"] < report["if_all_kept"]
    assert report["reduction"] > 1.5
