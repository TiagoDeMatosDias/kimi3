"""Phase 1 gates for Block Attention Residuals (paper section 2.2, Eqs. 8-10)."""

from __future__ import annotations

import torch

from kimi3.config import load_config
from kimi3.modules.attn_res import AttentionResiduals
from kimi3.modules.norm import rms_norm


def naive_full_attnres(
    embedding: torch.Tensor,
    layers: list[torch.nn.Module],
    queries: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Independent transcription of Eqs. 8-9, with every layer output its own
    source.  This is the oracle the block form must reproduce when N = L."""
    sources = [embedding]
    outputs = []
    for i, layer in enumerate(layers):
        stacked = torch.stack(sources, dim=0)
        keys = rms_norm(stacked, key_weight, eps)
        scores = torch.einsum("nbtd,d->nbt", keys, queries[i])
        alpha = torch.softmax(scores, dim=0)
        h = torch.einsum("nbt,nbtd->btd", alpha, stacked)
        out = layer(h)
        outputs.append(out)
        sources.append(out)
    return sources[-1], outputs


def naive_block_attnres(
    embedding: torch.Tensor,
    layers: list[torch.nn.Module],
    queries: torch.Tensor,
    key_weight: torch.Tensor,
    block_units: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Independent transcription of Eq. 10."""

    def mix(srcs: list[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        if len(srcs) == 1:
            return srcs[0]
        stacked = torch.stack(srcs, dim=0)
        keys = rms_norm(stacked, key_weight, eps)
        alpha = torch.softmax(torch.einsum("nbtd,d->nbt", keys, q), dim=0)
        return torch.einsum("nbt,nbtd->btd", alpha, stacked)

    blocks = [embedding]
    partial = None
    count = 0
    for i, layer in enumerate(layers):
        srcs = blocks if partial is None else [*blocks, partial]
        out = layer(mix(srcs, queries[i]))
        partial = out if partial is None else partial + out
        count += 1
        if count == block_units:
            blocks.append(partial)
            partial = None
            count = 0
    if partial is not None:
        blocks.append(partial)
    return mix(blocks, queries[len(layers)])


def build(dim: int, n_units: int, block_units: int, seed: int = 0):
    torch.manual_seed(seed)
    module = AttentionResiduals(dim, n_units, block_units)
    with torch.no_grad():
        module.queries.normal_(std=1.0)
        module.key_norm_weight.normal_(mean=1.0, std=0.1)
    layers = [torch.nn.Linear(dim, dim) for _ in range(n_units)]
    embedding = torch.randn(2, 5, dim)
    return module, layers, embedding


def run_module(module, layers, embedding):
    state = module.init_state(embedding)
    for i, layer in enumerate(layers):
        h = module.mix(state, i)
        state = module.add_output(state, layer(h))
    return module.finalize(state)


def test_block_form_matches_the_eq10_oracle() -> None:
    module, layers, emb = build(dim=8, n_units=9, block_units=3)
    got = run_module(module, layers, emb)
    want = naive_block_attnres(
        emb, layers, module.queries, module.key_norm_weight, block_units=3
    )
    assert torch.allclose(got, want, atol=1e-6)


def test_block_size_one_recovers_the_full_form() -> None:
    """With one unit per block, Eq. 10 degenerates to Eqs. 8-9: every layer output
    is its own source and each layer attends over all of them."""
    module, layers, emb = build(dim=8, n_units=6, block_units=1)
    state = module.init_state(emb)
    for i, layer in enumerate(layers):
        h = module.mix(state, i)
        state = module.add_output(state, layer(h))

    # Re-run the oracle, checking the intermediate mixes too.
    sources = [emb]
    for i, layer in enumerate(layers):
        stacked = torch.stack(sources, dim=0)
        keys = rms_norm(stacked, module.key_norm_weight, module.eps)
        alpha = torch.softmax(torch.einsum("nbtd,d->nbt", keys, module.queries[i]), dim=0)
        h = torch.einsum("nbt,nbtd->btd", alpha, stacked)
        sources.append(layer(h))

    assert len(state.blocks) == len(sources)
    for got, want in zip(state.blocks, sources):
        assert torch.allclose(got, want, atol=1e-6)


def test_embedding_is_always_a_source() -> None:
    """``b_0 = h_1``: every layer, however deep, can read the token embedding."""
    module, layers, emb = build(dim=8, n_units=12, block_units=4)
    state = module.init_state(emb)
    for i, layer in enumerate(layers):
        assert torch.equal(state.sources()[0], emb)
        state = module.add_output(state, layer(module.mix(state, i)))


def test_memory_is_bounded_by_block_count() -> None:
    """The point of the block form: live sources are O(N), not O(L)."""
    n_units, block_units = 40, 8
    module, layers, emb = build(dim=8, n_units=n_units, block_units=block_units)
    state = module.init_state(emb)
    peak = 0
    for i, layer in enumerate(layers):
        peak = max(peak, len(state.sources()))
        state = module.add_output(state, layer(module.mix(state, i)))
    # 1 embedding + at most N completed blocks + 1 running partial.
    assert peak <= n_units // block_units + 2
    assert peak < n_units


def test_attention_weights_form_a_distribution() -> None:
    module, layers, emb = build(dim=8, n_units=9, block_units=3)
    state = module.init_state(emb)
    for i, layer in enumerate(layers):
        w = module.attention_weights(state, i)
        assert torch.allclose(w.sum(dim=0), torch.ones_like(w.sum(dim=0)), atol=1e-6)
        assert torch.all(w >= 0)
        state = module.add_output(state, layer(module.mix(state, i)))


def test_key_rmsnorm_prevents_magnitude_domination() -> None:
    """Eq. 9 normalises keys precisely so a layer with a large-magnitude output
    cannot capture the attention weights by scale alone."""
    module, layers, emb = build(dim=8, n_units=4, block_units=1)
    state = module.init_state(emb)
    state = module.add_output(state, torch.randn(2, 5, 8))
    baseline = module.attention_weights(state, 1).clone()

    # Blow up one source by 1000x; direction unchanged, so weights must not move.
    state.blocks[1] = state.blocks[1] * 1000.0
    scaled = module.attention_weights(state, 1)
    assert torch.allclose(baseline, scaled, atol=1e-4)


def test_gradients_reach_every_depth() -> None:
    """Selective retrieval must not sever the path to early layers."""
    module, layers, emb = build(dim=8, n_units=9, block_units=3)
    emb.requires_grad_(True)
    out = run_module(module, layers, emb)
    out.square().mean().backward()
    assert emb.grad is not None and emb.grad.abs().sum() > 0
    for i, layer in enumerate(layers):
        assert layer.weight.grad is not None, f"layer {i} received no gradient"
        assert layer.weight.grad.abs().sum() > 0


def test_paper_partition_for_the_2p8t_config() -> None:
    """93 layers in blocks of 12 -> 8 blocks (last partial), 9 sources with the
    embedding.  At sublayer granularity that is 24 sublayers per block."""
    cfg = load_config("configs/k3_2p8t.yaml")
    m = cfg.model
    assert m.n_attnres_blocks == 8
    assert m.n_attnres_blocks + 1 == 9
    module = AttentionResiduals(
        m.dim, m.n_sublayers, m.attn_res.block_size * 2
    )
    assert module.block_units == 24
    assert module.n_units == 186
