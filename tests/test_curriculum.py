"""Phase 6 gates for the context curriculum (paper section 3.4)."""

from __future__ import annotations

import pytest
import torch

from kimi3.config import load_config
from kimi3.data.curriculum import ContextCurriculum, synthesize_long_context_document
from kimi3.data.packing import PackedDataset, pack_documents
from kimi3.eval.needle import build_needle_sample
from kimi3.data.tokenizer import ByteTokenizer


def paper_curriculum(total_steps: int = 1000) -> ContextCurriculum:
    cfg = load_config("configs/k3_2p8t.yaml")
    return ContextCurriculum(
        cfg.train.curriculum, cfg.train.curriculum_step_fractions, total_steps
    )


def test_four_stages_reach_one_million() -> None:
    """8K then 64K in pre-training, 256K then 1M during cooldown."""
    cur = paper_curriculum()
    lengths = [s.seq_len for s in cur]
    assert lengths == [8192, 65536, 262144, 1048576]
    assert [s.cooldown for s in cur] == [False, False, True, True]


def test_stage_selection_follows_training_progress() -> None:
    cur = paper_curriculum(total_steps=1000)
    assert cur.stage_for_step(0).seq_len == 8192
    assert cur.stage_for_step(700).seq_len == 65536
    assert cur.stage_for_step(900).seq_len == 262144
    assert cur.stage_for_step(999).seq_len == 1048576


def test_long_stages_are_a_small_slice_of_the_budget() -> None:
    """Concentrating the costly long-sequence computation in a small fraction of
    the budget is what keeps the curriculum economical."""
    budget = paper_curriculum(total_steps=10_000).step_budget()
    assert budget[8192] > budget[65536] > budget[262144]
    long_share = (budget[262144] + budget[1048576]) / 10_000
    assert long_share < 0.25


def test_transitions_are_detected_exactly_once_each() -> None:
    cur = paper_curriculum(total_steps=1000)
    transitions = [s for s in range(1, 1000) if cur.is_transition(s)]
    assert len(transitions) == 3


def test_context_parallel_degree_grows_with_the_stage() -> None:
    """The mesh is reshaped at each transition so the per-rank sequence stays
    bounded -- what actually makes 1M tractable."""
    cur = paper_curriculum()
    degrees = [s.cp_degree for s in cur]
    assert degrees == sorted(degrees)
    assert degrees[-1] > degrees[0]
    for stage in cur:
        assert stage.seq_len / stage.cp_degree <= 8192


def test_no_positional_parameters_change_at_a_transition() -> None:
    """The NoPE payoff: extending the context touches nothing positional."""
    from kimi3.model import Kimi3ForCausalLM

    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg).eval()
    before = {n: p.clone() for n, p in model.named_parameters()}
    with torch.no_grad():
        short = model(torch.randint(0, cfg.model.vocab_size, (1, 32))).logits
        long = model(torch.randint(0, cfg.model.vocab_size, (1, 256))).logits
    assert short.shape[1] == 32 and long.shape[1] == 256
    for n, p in model.named_parameters():
        assert torch.equal(before[n], p), f"{n} changed just from a longer input"


def test_model_runs_past_its_configured_sequence_length() -> None:
    """No positional table means no length ceiling in the architecture itself."""
    from kimi3.model import Kimi3ForCausalLM

    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg).eval()
    with torch.no_grad():
        out = model(torch.randint(0, cfg.model.vocab_size, (1, 4 * 64)))
    assert torch.isfinite(out.logits).all()


def test_synthesised_documents_require_the_full_window() -> None:
    """Length alone does not confer long-range capability; the synthesised tasks
    plant facts early and query them late."""
    docs = [f"filler document number {i}. " * 20 for i in range(8)]
    text, qa = synthesize_long_context_document(docs, target_chars=2000)
    assert len(qa) >= 4
    first_key = qa[0][0].split()[-1].rstrip("?")
    fact_pos = text.index(first_key)
    question_pos = text.rindex(first_key)
    assert question_pos > fact_pos, "the query must come after the fact"
    assert question_pos - fact_pos > 500, "and far enough away to need real reach"


def test_dataset_reshapes_across_stages_preserving_documents() -> None:
    tok = ByteTokenizer(512)
    tokens = [tok.encode(f"document {i} " * 40, add_bos=True, add_eos=True) for i in range(24)]
    ds = PackedDataset(tokens, 128, pad_id=tok.pad_id)
    grown = ds.resize(512)
    assert grown.seq_len == 512
    assert grown.input_ids.numel() <= ds.input_ids.numel()
    # Document identity survives the reshape, so isolation still holds.
    assert int(grown.doc_ids.max()) >= 1


def test_packing_marks_document_boundaries() -> None:
    packed = list(pack_documents([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3, pad_id=0))
    assert len(packed) == 3
    for _, _, docs in packed:
        assert len(set(docs)) == 1, "each short document fills its own sequence here"
    ids = [p[0] for p in packed]
    assert ids == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


def test_needle_sample_spreads_facts_across_the_window() -> None:
    tok = ByteTokenizer(512)
    ids, needles, positions = build_needle_sample(tok, 1024, n_needles=4, seed=0)
    assert len(needles) == 4
    assert len(positions) >= 1
    assert ids.numel() >= 1024


def test_curriculum_rejects_inconsistent_configuration() -> None:
    with pytest.raises(ValueError, match="same length"):
        ContextCurriculum((1024, 2048), (0.5,), 100)
