"""Gates for the shard handoff contract: what an external corpus builder
must produce for ``PackedDataset.from_shards`` to accept it."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from kimi3.data.packing import PackedDataset
from kimi3.model import doc_masks


def write_shards(directory, *, n_seq=8, seq_len=32, docs_per_seq=2):
    directory.mkdir(parents=True, exist_ok=True)
    tokens = np.random.default_rng(0).integers(0, 256, (n_seq, seq_len), dtype=np.uint16)
    docids = np.zeros((n_seq, seq_len), dtype=np.int32)
    cut = seq_len // docs_per_seq
    for d in range(1, docs_per_seq):
        docids[:, d * cut :] = d
    np.save(directory / "shard-00000.npy", tokens)
    np.save(directory / "docids-00000.npy", docids)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "format": "datamill/packed-v1",
                "tokenizer": "bytes-v1-512",
                "vocab_size": 512,
                "seq_len": seq_len,
                "sequences": n_seq,
            }
        )
    )
    return tokens, docids


def test_shards_load(tmp_path):
    tokens, docids = write_shards(tmp_path)
    ds = PackedDataset.from_shards(tmp_path)
    assert len(ds) == tokens.shape[0]
    assert ds.seq_len == tokens.shape[1]
    assert torch.equal(ds.input_ids, torch.from_numpy(tokens.astype("int64")))
    assert torch.equal(ds.doc_ids, torch.from_numpy(docids.astype("int64")))


def test_document_isolation_survives_the_handoff(tmp_path):
    """The reason ``docids`` exists: KDA resets its recurrent state at each
    boundary and MLA masks across it.  A shard set without this would silently
    train the model to attend across unrelated documents."""
    write_shards(tmp_path, seq_len=32, docs_per_seq=2)
    ds = PackedDataset.from_shards(tmp_path)
    batch = ds.batch(2)
    reset, attn = doc_masks(batch.doc_ids, ds.seq_len, torch.device("cpu"))

    boundary = 16
    assert bool(reset[0, boundary]), "KDA state must reset at the document boundary"
    assert not bool(attn[0, 0, boundary, boundary - 1]), "MLA must not attend across it"
    assert bool(attn[0, 0, boundary, boundary]), "attention within a document must hold"
    assert not bool(attn[0, 0, boundary - 1, boundary]), "and must stay causal"


def test_missing_manifest_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest"):
        PackedDataset.from_shards(tmp_path)


def test_unrecognised_format_is_rejected(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError, match="unrecognised shard format"):
        PackedDataset.from_shards(tmp_path)


def test_mismatched_shard_and_docid_counts_are_rejected(tmp_path):
    write_shards(tmp_path)
    (tmp_path / "docids-00000.npy").unlink()
    with pytest.raises(ValueError, match="mismatch"):
        PackedDataset.from_shards(tmp_path)


def test_batches_are_trainable(tmp_path):
    """A loaded shard set must drive a real forward/backward pass."""
    from kimi3.config import load_config
    from kimi3.model import Kimi3ForCausalLM

    write_shards(tmp_path, n_seq=4, seq_len=32)
    ds = PackedDataset.from_shards(tmp_path)
    cfg = load_config("configs/k3_nano.yaml")
    model = Kimi3ForCausalLM(cfg)
    batch = ds.batch(2)
    out = model(batch.input_ids, labels=batch.labels, doc_ids=batch.doc_ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
