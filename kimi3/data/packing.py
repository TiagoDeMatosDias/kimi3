"""Document packing with isolation.

Packing several documents into one fixed-length sequence keeps utilisation high,
but the boundaries have to be honoured: KDA's recurrent state must reset and MLA
must not attend across them.  Both masks are derived from the ``doc_ids`` this
module emits, so isolation is a property of the batch rather than something each
layer has to remember.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch import Tensor

__all__ = ["PackedBatch", "pack_documents", "PackedDataset"]


@dataclass
class PackedBatch:
    input_ids: Tensor       # (batch, seq)
    labels: Tensor          # (batch, seq), -100 where loss is masked
    doc_ids: Tensor         # (batch, seq), document index within the sequence

    def to(self, device, dtype=None) -> "PackedBatch":
        return PackedBatch(
            self.input_ids.to(device),
            self.labels.to(device),
            self.doc_ids.to(device),
        )

    @property
    def n_documents(self) -> int:
        return int(self.doc_ids.max()) + 1


def pack_documents(
    token_lists: Iterable[list[int]],
    seq_len: int,
    *,
    pad_id: int,
    drop_last: bool = True,
) -> Iterator[tuple[list[int], list[int], list[int]]]:
    """Greedily fill sequences of ``seq_len`` tokens.

    Yields ``(input_ids, labels, doc_ids)``.  A document longer than ``seq_len``
    is split across sequences and keeps its own id, so the pieces remain isolated
    from their neighbours but continuous with each other.
    """
    buf_ids: list[int] = []
    buf_labels: list[int] = []
    buf_docs: list[int] = []
    doc_counter = 0

    for tokens in token_lists:
        if not tokens:
            continue
        pos = 0
        while pos < len(tokens):
            room = seq_len - len(buf_ids)
            take = tokens[pos : pos + room]
            buf_ids.extend(take)
            buf_labels.extend(take)
            buf_docs.extend([doc_counter] * len(take))
            pos += len(take)
            if len(buf_ids) == seq_len:
                yield buf_ids, buf_labels, buf_docs
                buf_ids, buf_labels, buf_docs = [], [], []
                # A continuation of the same document keeps its identity only
                # within a sequence; across sequences the state is reset anyway.
        doc_counter += 1

    if buf_ids and not drop_last:
        pad = seq_len - len(buf_ids)
        yield (
            buf_ids + [pad_id] * pad,
            buf_labels + [-100] * pad,
            buf_docs + [buf_docs[-1] if buf_docs else 0] * pad,
        )


class PackedDataset:
    """Materialises packed sequences and serves shuffled batches.

    Small enough for the nano and micro rungs to hold in memory; the larger rungs
    swap in a streaming loader behind the same interface.
    """

    def __init__(
        self,
        token_lists: Iterable[list[int]],
        seq_len: int,
        *,
        pad_id: int,
        seed: int = 0,
    ):
        self.seq_len = seq_len
        self.pad_id = pad_id
        # Convert bounded chunks instead of retaining every Python list until
        # the final tensors are built.  This matters for multi-GB corpora.
        id_chunks: list[Tensor] = []
        doc_chunks: list[Tensor] = []
        pending_ids: list[list[int]] = []
        pending_docs: list[list[int]] = []
        chunk_sequences = 256
        for ids, _labels, docs in pack_documents(token_lists, seq_len, pad_id=pad_id):
            pending_ids.append(ids)
            pending_docs.append(docs)
            if len(pending_ids) >= chunk_sequences:
                id_chunks.append(torch.tensor(pending_ids, dtype=torch.long))
                doc_chunks.append(torch.tensor(pending_docs, dtype=torch.long))
                pending_ids, pending_docs = [], []
        if pending_ids:
            id_chunks.append(torch.tensor(pending_ids, dtype=torch.long))
            doc_chunks.append(torch.tensor(pending_docs, dtype=torch.long))
        if not id_chunks:
            raise ValueError("no full sequences could be packed; add data or shorten seq_len")
        self.input_ids = id_chunks[0] if len(id_chunks) == 1 else torch.cat(id_chunks)
        # Training uses drop_last=True here, so labels are exactly the input
        # tokens.  Sharing the storage avoids a second corpus-sized tensor.
        self.labels = self.input_ids
        self.doc_ids = doc_chunks[0] if len(doc_chunks) == 1 else torch.cat(doc_chunks)
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def batch(self, batch_size: int) -> PackedBatch:
        idx = torch.randint(
            0, len(self), (batch_size,), generator=self.generator
        )
        return PackedBatch(self.input_ids[idx], self.labels[idx], self.doc_ids[idx])

    def epoch(self, batch_size: int) -> Iterator[PackedBatch]:
        order = torch.randperm(len(self), generator=self.generator)
        for i in range(0, len(self) - batch_size + 1, batch_size):
            idx = order[i : i + batch_size]
            yield PackedBatch(self.input_ids[idx], self.labels[idx], self.doc_ids[idx])

    @classmethod
    def from_shards(cls, directory: str | Path, *, seed: int = 0,
                    split: str | None = None) -> "PackedDataset":
        """Load shards emitted by ``datamill`` (format ``datamill/packed-v1``).

        The ``docids`` array is what preserves document isolation end to end: KDA
        resets its recurrent state at each boundary and MLA masks across them, so
        a shard set without it would silently train the model to attend across
        unrelated documents.
        """
        import json

        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"no manifest.json in {directory}")
        manifest = json.loads(manifest_path.read_text())
        if not str(manifest.get("format", "")).startswith("datamill/packed"):
            raise ValueError(f"unrecognised shard format {manifest.get('format')!r}")

        token_files = sorted(directory.glob("shard-*.npy"))
        docid_files = sorted(directory.glob("docids-*.npy"))
        if len(token_files) != len(docid_files) or not token_files:
            raise ValueError(f"shard/docid file mismatch in {directory}")

        tokens = np.concatenate([np.load(f) for f in token_files], axis=0)
        docids = np.concatenate([np.load(f) for f in docid_files], axis=0)

        out = cls.__new__(cls)
        out.seq_len = int(manifest["seq_len"])
        out.pad_id = int(manifest.get("pad_id", 256))
        out.input_ids = torch.from_numpy(tokens.astype("int64"))
        out.labels = out.input_ids
        out.doc_ids = torch.from_numpy(docids.astype("int64"))
        out.generator = torch.Generator().manual_seed(seed)
        out.manifest = manifest
        _ = split
        return out

    def resize(self, seq_len: int) -> "PackedDataset":
        """Re-shape to a new context length for a curriculum stage transition.

        Shortening splits each sequence; lengthening concatenates neighbours,
        preserving document identity so isolation still holds.
        """
        flat_ids = self.input_ids.reshape(-1)
        flat_labels = self.labels.reshape(-1)
        flat_docs = self.doc_ids.reshape(-1)
        # Make document ids unique across the flattened stream before re-chunking.
        boundaries = torch.ones_like(flat_docs, dtype=torch.bool)
        boundaries[1:] = flat_docs[1:] != flat_docs[:-1]
        unique_docs = boundaries.cumsum(0) - 1

        n = (flat_ids.numel() // seq_len) * seq_len
        if n == 0:
            raise ValueError(f"not enough tokens for seq_len={seq_len}")
        out = PackedDataset.__new__(PackedDataset)
        out.seq_len = seq_len
        out.pad_id = self.pad_id
        out.input_ids = flat_ids[:n].view(-1, seq_len)
        out.labels = flat_labels[:n].view(-1, seq_len)
        out.doc_ids = unique_docs[:n].view(-1, seq_len)
        out.generator = self.generator
        return out
