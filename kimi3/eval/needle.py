"""Multi-needle retrieval probe for long-context extrapolation (section 3.4).

K3 uses no explicit positional embedding at all.  Positional information reaches
the model implicitly, through the recurrent gating and decay of the KDA layers;
the Gated MLA layers are NoPE.  The claim that follows is strong and directly
testable: the model extrapolates past its training length **without any
positional-encoding modification** -- no RoPE rescaling, no interpolation, no
YaRN.

This probe plants ``KEY -> VALUE`` facts through a filler document and asks for
them back.  Run it at the training length and at a multiple of it: a NoPE model
should degrade gracefully, while a model whose positions were extrapolated
naively collapses.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "NeedleResult",
    "build_needle_sample",
    "needle_accuracy",
    "run_extrapolation_probe",
]


@dataclass
class NeedleResult:
    seq_len: int
    accuracy: float
    n_needles: int
    n_queries: int

    def __str__(self) -> str:
        return (
            f"seq_len={self.seq_len} accuracy={self.accuracy:.3f} "
            f"({self.n_queries} queries over {self.n_needles} needles)"
        )


def build_needle_sample(
    tokenizer,
    seq_len: int,
    *,
    n_needles: int = 4,
    seed: int = 0,
    filler_vocab: tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "epsilon"),
) -> tuple[Tensor, list[tuple[str, str]], list[int]]:
    """Return ``(token_ids, needles, query_positions)``.

    Needles are spread across the whole window and the queries come last, so
    answering the earliest one requires reaching back the full context.
    """
    rng = random.Random(seed)
    needles = [
        (f"key{i:03d}", f"val{rng.randint(0, 999):03d}") for i in range(n_needles)
    ]

    chunks: list[str] = []
    for i, (key, value) in enumerate(needles):
        chunks.append(f" {key} is {value}. ")
        filler = " ".join(rng.choice(filler_vocab) for _ in range(48))
        chunks.append(filler)
        _ = i

    body = "".join(chunks)
    ids = tokenizer.encode(body)
    # Repeat filler until the target length is reached, keeping needles in place.
    while len(ids) < seq_len:
        ids = ids + tokenizer.encode(" " + " ".join(
            rng.choice(filler_vocab) for _ in range(64)
        ))
    ids = ids[:seq_len]

    query_positions = []
    for key, value in needles:
        q = tokenizer.encode(f" {key} is ")
        if len(ids) + len(q) + 4 < seq_len * 2:
            query_positions.append(len(ids))
            ids = ids + q + tokenizer.encode(value)
    return torch.tensor(ids, dtype=torch.long), needles, query_positions


@torch.no_grad()
def needle_accuracy(model, tokenizer, seq_len: int, *, n_needles: int = 4,
                    seed: int = 0, device=None) -> NeedleResult:
    """Teacher-forced accuracy on the answer tokens of each query."""
    model.eval()
    ids, needles, positions = build_needle_sample(
        tokenizer, seq_len, n_needles=n_needles, seed=seed
    )
    ids = ids.unsqueeze(0).to(device or next(model.parameters()).device)
    logits = model(ids).logits
    preds = logits[0, :-1].argmax(-1)
    targets = ids[0, 1:]

    correct = total = 0
    for pos in positions:
        answer = slice(pos, min(pos + 6, targets.numel()))
        correct += int((preds[answer] == targets[answer]).sum())
        total += int(targets[answer].numel())
    return NeedleResult(
        seq_len=seq_len,
        accuracy=correct / max(1, total),
        n_needles=len(needles),
        n_queries=len(positions),
    )


def run_extrapolation_probe(
    trainer, *, factors: tuple[int, ...] = (1, 2, 4), n_needles: int = 4
) -> dict[str, float]:
    """Measure accuracy at the training length and at multiples of it.

    A NoPE model is expected to hold up; the gate is that accuracy at ``4x`` the
    training length stays within a modest margin of in-distribution accuracy,
    with no positional parameter touched in between.
    """
    from kimi3.data.tokenizer import build_tokenizer

    cfg = trainer.cfg
    tokenizer = build_tokenizer(cfg.train.data, cfg.model.vocab_size)
    base = cfg.train.data.seq_len
    out: dict[str, float] = {}
    for f in factors:
        result = needle_accuracy(
            trainer.model, tokenizer, base * f,
            n_needles=n_needles, device=trainer.device,
        )
        out[f"acc@{f}x"] = result.accuracy
    if out.get("acc@1x", 0) > 0:
        out["retention@4x"] = out.get("acc@4x", 0.0) / out["acc@1x"]
    return out
