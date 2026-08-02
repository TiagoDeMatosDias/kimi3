"""Phase 2 gates for the assembled backbone (paper section 2)."""

from __future__ import annotations

import pytest
import torch

from kimi3.config import count_params, load_config
from kimi3.model import Kimi3ForCausalLM, doc_masks
from kimi3.modules.kda import KimiDeltaAttention
from kimi3.modules.mla import GatedMLA
from kimi3.modules.moe import DenseFFN, StableLatentMoE


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/k3_nano.yaml")


@pytest.fixture(scope="module")
def model(cfg):
    torch.manual_seed(0)
    return Kimi3ForCausalLM(cfg).eval()


# --- structure --------------------------------------------------------------


def test_layer_schedule_is_three_to_one_plus_a_trailing_global(model, cfg) -> None:
    kinds = [type(l.attn).__name__ for l in model.model.layers]
    assert kinds[:4] == ["KimiDeltaAttention"] * 3 + ["GatedMLA"]
    assert kinds[-1] == "GatedMLA", "the final layer must always be global"
    assert sum(k == "KimiDeltaAttention" for k in kinds) == cfg.model.n_kda_layers
    assert sum(k == "GatedMLA" for k in kinds) == cfg.model.n_mla_layers


def test_only_the_leading_layer_is_dense(model, cfg) -> None:
    ffns = [type(l.ffn).__name__ for l in model.model.layers]
    assert ffns[0] == "DenseFFN"
    assert all(f == "StableLatentMoE" for f in ffns[1:])
    assert ffns.count("DenseFFN") == cfg.model.n_dense_layers


def test_analytic_count_matches_the_built_model(cfg) -> None:
    """The strongest check on the 2.8T figure: the counter is validated against a
    real build at nano scale."""
    built = Kimi3ForCausalLM(cfg)
    pc = count_params(cfg)
    actual = sum(p.numel() for p in built.parameters())
    assert abs(actual - (pc.total + pc.mtp)) / actual < 1e-3


def test_embeddings_are_tied(model) -> None:
    assert model.lm_head.weight is model.model.embed_tokens.weight


def test_no_positional_state_anywhere(model) -> None:
    """NoPE end to end: nothing to retune when extending the context."""
    names = {n.lower() for n, _ in model.named_parameters()}
    names |= {n.lower() for n, _ in model.named_buffers()}
    for banned in ("rope", "inv_freq", "position_emb", "alibi"):
        assert not any(banned in n for n in names), banned


# --- forward ----------------------------------------------------------------


def test_forward_and_losses(model, cfg) -> None:
    ids = torch.randint(0, cfg.model.vocab_size, (2, 48))
    out = model(ids, labels=ids)
    assert out.logits.shape == (2, 48, cfg.model.vocab_size)
    assert out.lm_loss is not None and out.mtp_loss is not None
    assert torch.isfinite(out.loss)
    # The combined loss weights MTP as configured.
    expected = out.lm_loss + cfg.model.mtp.loss_weight * out.mtp_loss
    assert torch.allclose(out.loss, expected, atol=1e-5)


def test_initial_loss_is_the_uniform_entropy(cfg) -> None:
    """A correctly initialised model starts at ln(vocab)."""
    import math

    torch.manual_seed(0)
    fresh = Kimi3ForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.model.vocab_size, (2, 64))
    lm = float(fresh(ids, labels=ids).lm_loss.detach())
    assert lm == pytest.approx(math.log(cfg.model.vocab_size), rel=0.02)


def test_causality(model, cfg) -> None:
    ids = torch.randint(0, cfg.model.vocab_size, (1, 32))
    with torch.no_grad():
        base = model(ids).logits
        changed = ids.clone()
        changed[0, 20:] = (changed[0, 20:] + 7) % cfg.model.vocab_size
        after = model(changed).logits
    assert torch.allclose(base[:, :20], after[:, :20], atol=1e-4)
    assert not torch.allclose(base[:, 20:], after[:, 20:], atol=1e-4)


def test_document_isolation_end_to_end(model, cfg) -> None:
    """A packed document must produce the same logits as if it were alone --
    otherwise KDA state and MLA attention leak across boundaries."""
    torch.manual_seed(0)
    a = torch.randint(0, cfg.model.vocab_size, (1, 16))
    b = torch.randint(0, cfg.model.vocab_size, (1, 16))
    packed = torch.cat([a, b], dim=1)
    doc_ids = torch.cat([torch.zeros(1, 16), torch.ones(1, 16)], dim=1).long()
    with torch.no_grad():
        together = model(packed, doc_ids=doc_ids).logits[:, 16:]
        alone = model(b, doc_ids=torch.zeros(1, 16, dtype=torch.long)).logits
    assert torch.allclose(together, alone, atol=1e-4)


def test_doc_masks_derive_both_masks() -> None:
    doc_ids = torch.tensor([[0, 0, 1, 1, 1]])
    reset, attn = doc_masks(doc_ids, 5, torch.device("cpu"))
    assert reset.tolist() == [[True, False, True, False, False]]
    assert attn is not None
    assert not bool(attn[0, 0, 3, 1]), "attention must not cross a document boundary"
    assert bool(attn[0, 0, 3, 2])
    assert not bool(attn[0, 0, 1, 2]), "and must stay causal"


def test_attention_residuals_are_wired_in(model, cfg) -> None:
    assert model.model.attn_res is not None
    # Sublayer granularity with a block measured in decoder layers.
    assert model.model.attn_res.n_units == 2 * cfg.model.n_layers
    assert model.model.attn_res.block_units == 2 * cfg.model.attn_res.block_size


def test_disabling_attention_residuals_still_runs(cfg) -> None:
    from dataclasses import replace

    off = replace(cfg, model=replace(cfg.model, attn_res=replace(cfg.model.attn_res, enabled=False)))
    m = Kimi3ForCausalLM(off).eval()
    ids = torch.randint(0, off.model.vocab_size, (1, 16))
    assert torch.isfinite(m(ids, labels=ids).loss)


# --- training-related -------------------------------------------------------


def test_gradient_checkpointing_gives_identical_gradients(cfg) -> None:
    torch.manual_seed(0)
    ids = torch.randint(0, cfg.model.vocab_size, (1, 32))

    grads = []
    for enabled in (False, True):
        torch.manual_seed(0)
        m = Kimi3ForCausalLM(cfg)
        m.set_gradient_checkpointing(enabled)
        m.train()
        m(ids, labels=ids).loss.backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})

    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert torch.allclose(grads[0][name], grads[1][name], atol=1e-5), name


def test_every_parameter_receives_gradient(model, cfg) -> None:
    m = Kimi3ForCausalLM(cfg)
    m.train()
    ids = torch.randint(0, cfg.model.vocab_size, (1, 32))
    m(ids, labels=ids).loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert missing == [], missing


def test_seeded_runs_are_deterministic(cfg) -> None:
    outs = []
    for _ in range(2):
        torch.manual_seed(1234)
        m = Kimi3ForCausalLM(cfg).eval()
        ids = torch.randint(0, cfg.model.vocab_size, (1, 24))
        with torch.no_grad():
            outs.append(m(ids).logits)
    assert torch.equal(outs[0], outs[1])


def test_router_bias_update_is_driven_by_the_model(cfg) -> None:
    torch.manual_seed(0)
    m = Kimi3ForCausalLM(cfg)
    m.train()
    ids = torch.randint(0, cfg.model.vocab_size, (2, 64))
    m(ids, labels=ids)
    before = [r.bias.clone() for r in m.model.routers()]
    m.model.update_router_biases()
    after = [r.bias for r in m.model.routers()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_generation_with_cache_matches_a_full_forward(cfg) -> None:
    """Incremental decoding through the KDA and MLA caches must reproduce the
    parallel forward."""
    torch.manual_seed(0)
    m = Kimi3ForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.model.vocab_size, (1, 12))
    with torch.no_grad():
        full = m(ids).logits
        caches = m.init_caches(1)
        steps = [m(ids[:, i : i + 1], caches=caches).logits for i in range(12)]
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=2e-3, rtol=2e-3)


def test_generate_produces_new_tokens(cfg) -> None:
    torch.manual_seed(0)
    m = Kimi3ForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.model.vocab_size, (1, 8))
    out = m.generate(prompt, max_new_tokens=5, greedy=True)
    assert out.shape == (1, 13)
    assert torch.equal(out[:, :8], prompt)
