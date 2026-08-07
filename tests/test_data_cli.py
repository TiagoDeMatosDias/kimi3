"""Gates for reaching real corpora from the pre-training entry point.

``JsonlSource`` and ``PackedDataset.from_shards`` were both implemented and
tested in isolation while ``build_dataset`` could only construct a
``TextDirectorySource`` or the synthetic corpus, so neither was reachable from
any command line.  These gates assert the wiring, not the loaders.
"""

from __future__ import annotations

import json

import pytest
import torch

from kimi3.config import load_config
from kimi3.train.pretrain import build_dataset
from tests.test_shard_handoff import write_shards

CONFIG = "configs/k3_nano.yaml"


def cfg():
    return load_config(CONFIG)


def write_jsonl(path, *, n_docs=120, key="text", marker="alpha"):
    """Documents long and varied enough to survive quality filtering and dedup."""
    lines = []
    for i in range(n_docs):
        body = " ".join(f"{marker} document {i} sentence {j} of the corpus." for j in range(12))
        lines.append(json.dumps({key: body, "domain": "web"}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_jsonl_is_reachable_from_build_dataset(tmp_path):
    path = write_jsonl(tmp_path / "corpus.jsonl")
    ds = build_dataset(cfg(), jsonl_paths=(str(path),))
    assert len(ds) > 0
    assert ds.seq_len == cfg().train.data.seq_len


def test_jsonl_text_key_is_honoured(tmp_path):
    path = write_jsonl(tmp_path / "corpus.jsonl", key="content")
    with pytest.raises(ValueError, match="no full sequences"):
        build_dataset(cfg(), jsonl_paths=(str(path),))
    ds = build_dataset(cfg(), jsonl_paths=(str(path),), text_key="content")
    assert len(ds) > 0


def test_text_dir_is_reachable_from_build_dataset(tmp_path):
    for i in range(60):
        body = " ".join(f"beta document {i} sentence {j} of the corpus." for j in range(24))
        (tmp_path / f"doc{i:03d}.txt").write_text(body)
    ds = build_dataset(cfg(), text_dirs=(str(tmp_path),))
    assert len(ds) > 0


def test_parallel_text_dir_preprocessing_matches_serial(tmp_path):
    for i in range(8):
        body = " ".join(
            f"parallel document {i} sentence {j} with unicode café and résumé."
            for j in range(32)
        )
        (tmp_path / f"doc{i:03d}.txt").write_text(body, encoding="utf-8")

    serial = build_dataset(cfg(), text_dirs=(str(tmp_path),), workers=1)
    parallel = build_dataset(cfg(), text_dirs=(str(tmp_path),), workers=2)
    assert torch.equal(parallel.input_ids, serial.input_ids)
    assert torch.equal(parallel.labels, serial.labels)
    assert torch.equal(parallel.doc_ids, serial.doc_ids)


def test_text_preprocessing_cache_is_reusable(tmp_path):
    for i in range(8):
        body = " ".join(f"cached document {i} sentence {j} of the corpus." for j in range(32))
        (tmp_path / f"doc{i:03d}.txt").write_text(body)
    cache = tmp_path / "cache"

    first = build_dataset(
        cfg(), text_dirs=(str(tmp_path),), workers=1,
        dedupe_mode="exact", cache_dir=cache,
    )
    second = build_dataset(
        cfg(), text_dirs=(str(tmp_path),), workers=1,
        dedupe_mode="exact", cache_dir=cache,
    )
    assert torch.equal(first.input_ids, second.input_ids)
    assert torch.equal(first.labels, second.labels)
    assert torch.equal(first.doc_ids, second.doc_ids)
    assert len(list(cache.rglob("manifest.json"))) == 1


def test_command_line_sources_override_the_config(tmp_path):
    """A config naming a directory must not silently win over an explicit flag."""
    import dataclasses

    base = cfg()
    data = dataclasses.replace(base.train.data, sources=(str(tmp_path / "missing"),))
    overridden = dataclasses.replace(base, train=dataclasses.replace(base.train, data=data))

    path = write_jsonl(tmp_path / "corpus.jsonl")
    ds = build_dataset(overridden, jsonl_paths=(str(path),))
    assert len(ds) > 0  # the empty config directory would have packed nothing


def test_shards_bypass_tokenisation_and_keep_document_ids(tmp_path):
    tokens, _ = write_shards(tmp_path, n_seq=200, seq_len=32)
    ds = build_dataset(cfg(), shards=str(tmp_path))
    # 200 x 32 = 6400 tokens, re-chunked to the config's 2048.
    assert ds.seq_len == cfg().train.data.seq_len
    assert len(ds) == 6400 // cfg().train.data.seq_len
    flat = torch.from_numpy(tokens.astype("int64")).reshape(-1)
    assert torch.equal(ds.input_ids.reshape(-1), flat[: ds.input_ids.numel()])
    assert ds.doc_ids.max() > 0, "document boundaries must survive the re-chunk"


def test_shards_at_the_config_length_are_left_alone(tmp_path):
    write_shards(tmp_path, n_seq=4, seq_len=cfg().train.data.seq_len, docs_per_seq=2)
    ds = build_dataset(cfg(), shards=str(tmp_path))
    assert len(ds) == 4


def test_no_arguments_still_yields_the_synthetic_corpus():
    ds = build_dataset(cfg(), n_docs=64)
    assert len(ds) > 0
