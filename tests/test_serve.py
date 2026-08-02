"""Phase 8 gates for inference and serving (paper section 5.4)."""

from __future__ import annotations

import pytest
import torch

from kimi3.serve.decode import (
    DraftProjections,
    snapshot_cost_ratio,
    verify_and_rebuild,
)
from kimi3.serve.eagle3 import (
    FeatureFusion,
    acceptance_rate,
    lk_loss,
    speedup_from_acceptance,
)
from kimi3.serve.paged_cache import (
    PagedCache,
    PageKind,
    PagePool,
    head_slice,
    pack_heads,
    unpack_heads,
)
from kimi3.serve.prefix_cache import PrefixCache


# --- unified paged cache ----------------------------------------------------


def test_both_cache_kinds_share_one_pool() -> None:
    """One free list, one allocator, one eviction path for both page kinds."""
    pool = PagePool(page_bytes=4096, n_pages=8)
    a = pool.allocate(PageKind.MLA_KV)
    b = pool.allocate(PageKind.KDA_STATE)
    assert a.data.numel() == b.data.numel(), "pages must be normalised to one size"
    assert len(pool.free) == 6
    pool.release(a.ident)
    pool.release(b.ident)
    assert len(pool.free) == 8


def test_pool_exhaustion_is_explicit() -> None:
    pool = PagePool(page_bytes=1024, n_pages=2)
    pool.allocate(PageKind.MLA_KV)
    pool.allocate(PageKind.KDA_STATE)
    with pytest.raises(MemoryError):
        pool.allocate(PageKind.MLA_KV)


def test_heads_are_stored_contiguously() -> None:
    """Each head's byte stream is self-contained, so it is the minimal unit of
    cross-node transfer when prefill and decode run at different TP degrees."""
    heads, dk, dv = 4, 8, 8
    state = torch.arange(heads * dk * dv, dtype=torch.float32).reshape(heads, dk, dv)
    flat = pack_heads(state)
    for h in range(heads):
        assert torch.equal(head_slice(flat, h, dk, dv).reshape(dk, dv), state[h])
    assert torch.equal(unpack_heads(flat, heads, dk, dv), state)


def test_kda_state_round_trips_through_a_page() -> None:
    pool = PagePool(page_bytes=8192, n_pages=4)
    cache = PagedCache(pool)
    state = torch.randn(2, 8, 8)
    cache.store_kda(layer=3, state=state)
    assert torch.allclose(cache.load_kda(3, 2, 8, 8), state)


def test_mla_pages_fill_incrementally() -> None:
    pool = PagePool(page_bytes=8192, n_pages=8)
    cache = PagedCache(pool, tokens_per_page=512)
    cache.append_mla(600)
    assert len(cache.mla_pages) == 2
    assert cache.length == 600


def test_release_returns_every_page() -> None:
    pool = PagePool(page_bytes=4096, n_pages=8)
    cache = PagedCache(pool, tokens_per_page=256)
    cache.append_mla(700)
    cache.store_kda(0, torch.randn(2, 4, 4))
    assert pool.utilisation() > 0
    cache.release()
    assert pool.utilisation() == 0.0


# --- prefix cache -----------------------------------------------------------


def make_cache(**kw) -> PrefixCache:
    base = dict(hash_block_tokens=512, physical_block_tokens=6144, n_kda_groups=2)
    base.update(kw)
    return PrefixCache(**base)


def test_hash_granularity_is_finer_than_the_physical_block() -> None:
    """The decoupling that makes caching useful at all: 12 hash blocks inside one
    physical block."""
    cache = make_cache()
    assert cache.hash_blocks_per_physical == 12


def test_hit_at_an_arbitrary_hash_boundary_inside_a_physical_block() -> None:
    """Figure 12: a request matching 2800 tokens hits at B = 2560 = 5 x 512,
    deep inside a 6144-token physical block, and resumes prefill from there."""
    cache = make_cache()
    tokens = list(range(6144))
    cache.register(tokens)
    for b in (512, 1024, 1536, 2048, 2560):
        cache.persist_kda_checkpoint(b)

    result = cache.lookup(tokens[:2800])
    assert result.hit
    assert result.matched_tokens == 2560
    assert result.kda_checkpoint == 2560
    assert result.matched_tokens % cache.hash_block_tokens == 0
    assert result.matched_tokens % cache.physical_block_tokens != 0


def test_hit_requires_a_kda_checkpoint() -> None:
    """Stage 2: without a persisted recurrent state the MLA match is unusable."""
    cache = make_cache()
    tokens = list(range(2048))
    cache.register(tokens)
    assert not cache.lookup(tokens).hit          # no checkpoints persisted yet
    cache.persist_kda_checkpoint(1024)
    assert cache.lookup(tokens).matched_tokens == 1024


def test_checkpoint_must_exist_in_every_kda_group() -> None:
    """Rule 3: a checkpoint is hittable in every group or in none."""
    cache = make_cache(n_kda_groups=3)
    tokens = list(range(1024))
    cache.register(tokens)
    cache.persist_kda_checkpoint(512, groups=[0, 1])     # missing from group 2
    assert not cache.lookup(tokens).hit
    cache.persist_kda_checkpoint(512, groups=[2])
    assert cache.lookup(tokens).matched_tokens == 512


def test_evicting_one_group_invalidates_its_siblings_atomically() -> None:
    cache = make_cache(n_kda_groups=2)
    tokens = list(range(1024))
    cache.register(tokens)
    cache.persist_kda_checkpoint(512)
    assert cache.lookup(tokens).hit
    cache.evict_kda_checkpoint(512)
    assert not cache.lookup(tokens).hit
    assert all(512 not in g for g in cache.kda_checkpoints.values())


def test_unready_blocks_are_excluded_from_matching() -> None:
    """Rule 2: a block registered this step would hand over the previous owner's
    bytes until its GPU copy lands."""
    cache = make_cache()
    tokens = list(range(1024))
    digests = cache.register(tokens, ready=False)
    cache.persist_kda_checkpoint(512)
    cache.persist_kda_checkpoint(1024)
    assert not cache.lookup(tokens).hit
    for d in digests:
        cache.mark_ready(d)
    assert cache.lookup(tokens).hit


def test_checkpoints_must_be_hash_aligned() -> None:
    cache = make_cache()
    with pytest.raises(ValueError, match="hash-block boundaries"):
        cache.persist_kda_checkpoint(700)


def test_divergent_prefix_does_not_match() -> None:
    cache = make_cache()
    cache.register(list(range(1024)))
    cache.persist_kda_checkpoint(512)
    other = [999] + list(range(1, 1024))
    assert not cache.lookup(other).hit


def test_shared_free_list_across_groups() -> None:
    """Rule 1: all cache groups draw blocks from one list."""
    cache = make_cache()
    a = cache.allocate_block()
    b = cache.allocate_block()
    assert a != b
    cache.free_list.append(a)
    assert cache.allocate_block() == a


# --- speculative decoding ---------------------------------------------------


def test_rebuilding_from_projections_is_exact() -> None:
    """Replaying accepted draft tokens from the committed state reproduces the
    state exactly -- no snapshot, no rollback."""
    from kimi3.modules.kda_ref import kda_step

    torch.manual_seed(0)
    b, h, dk, dv, draft = 2, 3, 8, 8, 5
    committed = torch.randn(b, h, dk, dv, dtype=torch.float64)
    proj = DraftProjections(
        q=torch.randn(draft, b, h, dk, dtype=torch.float64),
        k=torch.randn(draft, b, h, dk, dtype=torch.float64),
        v=torch.randn(draft, b, h, dv, dtype=torch.float64),
        g=-5.0 * torch.sigmoid(torch.randn(draft, b, h, dk, dtype=torch.float64)),
        beta=torch.sigmoid(torch.randn(draft, b, h, dtype=torch.float64)),
    )
    for n_accepted in range(draft + 1):
        rebuilt, _ = verify_and_rebuild(committed, proj, n_accepted)
        want = committed.clone()
        for i in range(n_accepted):
            _, want = kda_step(proj.q[i], proj.k[i], proj.v[i], proj.g[i], proj.beta[i], want)
        assert torch.allclose(rebuilt, want, rtol=1e-12), n_accepted


def test_rejection_costs_only_a_short_replay() -> None:
    """Accepting fewer tokens simply replays fewer -- the committed state is
    never corrupted by the rejected ones."""
    torch.manual_seed(0)
    committed = torch.randn(1, 2, 4, 4, dtype=torch.float64)
    proj = DraftProjections(
        q=torch.randn(4, 1, 2, 4, dtype=torch.float64),
        k=torch.randn(4, 1, 2, 4, dtype=torch.float64),
        v=torch.randn(4, 1, 2, 4, dtype=torch.float64),
        g=-torch.rand(4, 1, 2, 4, dtype=torch.float64),
        beta=torch.rand(4, 1, 2, dtype=torch.float64),
    )
    partial, _ = verify_and_rebuild(committed, proj, 2)
    full, _ = verify_and_rebuild(committed, proj, 4)
    assert not torch.allclose(partial, full)
    again, _ = verify_and_rebuild(committed, proj, 2)
    assert torch.allclose(partial, again), "replay must be deterministic"


def test_projection_cache_is_smaller_than_state_snapshots() -> None:
    """Why projections are cached instead of the state."""
    assert snapshot_cost_ratio(heads=96, dk=128, dv=128, draft_len=7) > 20


# --- EAGLE-3 ----------------------------------------------------------------


def test_fusion_starts_as_the_high_level_feature() -> None:
    """``W_E3 = [0 0 I]``: at initialisation the fused representation coincides
    with the input the MTP layer was pre-trained on."""
    fusion = FeatureFusion(dim=16, n_sources=3)
    low, mid, high = (torch.randn(2, 5, 16) for _ in range(3))
    assert torch.allclose(fusion([low, mid, high]), high, atol=1e-6)


def test_fusion_learns_to_use_lower_levels() -> None:
    fusion = FeatureFusion(dim=8, n_sources=3)
    feats = [torch.randn(1, 3, 8) for _ in range(3)]
    fusion(feats).sum().backward()
    grad = fusion.proj.weight.grad
    assert grad is not None
    assert float(grad[:, :8].abs().sum()) > 0, "the low-level path must be trainable"


def test_fusion_rejects_the_wrong_source_count() -> None:
    fusion = FeatureFusion(dim=8, n_sources=3)
    with pytest.raises(ValueError):
        fusion([torch.randn(1, 2, 8)])


def test_lk_loss_is_the_negative_log_acceptance_rate() -> None:
    torch.manual_seed(0)
    target = torch.randn(2, 4, 32)
    draft = torch.randn(2, 4, 32)
    p = torch.softmax(target, -1)
    q = torch.softmax(draft, -1)
    want = -torch.log(acceptance_rate(p, q)).mean()
    assert torch.allclose(lk_loss(target, draft), want, atol=1e-6)


def test_lk_loss_is_zero_for_a_perfect_draft() -> None:
    logits = torch.randn(2, 3, 16)
    assert float(lk_loss(logits, logits)) == pytest.approx(0.0, abs=1e-6)


def test_lk_loss_prefers_acceptance_over_kl() -> None:
    """A draft can improve acceptance while its KL gets no better -- which is why
    the LK loss is optimised directly."""
    torch.manual_seed(0)
    target = torch.tensor([[[2.0, 1.0, 0.0, -5.0]]])
    good = torch.tensor([[[2.0, 1.0, 0.0, -1.0]]])
    lk_good = float(lk_loss(target, good))
    p = torch.softmax(target, -1)
    assert lk_good < float(-torch.log(torch.minimum(p, torch.full_like(p, 0.25)).sum()))


def test_acceptance_rate_bounds() -> None:
    p = torch.softmax(torch.randn(3, 8), -1)
    q = torch.softmax(torch.randn(3, 8), -1)
    rate = acceptance_rate(p, q)
    assert torch.all(rate > 0) and torch.all(rate <= 1.0 + 1e-6)


def test_speedup_grows_with_acceptance() -> None:
    assert speedup_from_acceptance(0.9, 7) > speedup_from_acceptance(0.5, 7)
    assert speedup_from_acceptance(1.0, 7) == 8.0
