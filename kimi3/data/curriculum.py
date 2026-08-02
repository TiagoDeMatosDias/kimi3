"""Progressive context extension (paper section 3.4).

K3 reaches its 1M-token window through a four-stage curriculum rather than
training at full length throughout: 8K then 64K during pre-training, 256K then 1M
during cooldown.  Concentrating the expensive long-sequence computation in a
small fraction of the total budget keeps the curriculum economical while still
letting the model adapt gradually to longer-range dependencies.

Nothing positional changes at a transition -- K3 is NoPE, so there is no
frequency base to retune and no interpolation to apply.  What does change is the
*shape* of training: the KDA context-parallel mesh, the activation policy, and
the data mixture.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CurriculumStage", "ContextCurriculum"]


@dataclass(frozen=True)
class CurriculumStage:
    index: int
    seq_len: int
    #: Fraction of total training steps at which this stage ends.
    end_fraction: float
    #: Suggested context-parallel degree, so the per-rank sequence stays bounded.
    cp_degree: int
    #: Whether this stage belongs to the cooldown phase.
    cooldown: bool

    def __str__(self) -> str:
        phase = "cooldown" if self.cooldown else "pre-training"
        return f"stage {self.index}: {self.seq_len:,} tokens ({phase}, cp={self.cp_degree})"


class ContextCurriculum:
    """Maps a training step to its context length and parallelism shape."""

    def __init__(
        self,
        lengths: tuple[int, ...],
        fractions: tuple[float, ...],
        total_steps: int,
        *,
        max_tokens_per_rank: int = 8192,
        cooldown_from: int | None = None,
    ):
        if len(lengths) != len(fractions):
            raise ValueError("lengths and fractions must have the same length")
        self.total_steps = total_steps
        # The paper's split: the first half of the stages is pre-training, the
        # rest is cooldown.  With the default (8K, 64K, 256K, 1M) that puts 256K
        # and 1M in cooldown, as in section 3.4.
        cooldown_from = len(lengths) // 2 if cooldown_from is None else cooldown_from
        self.stages = tuple(
            CurriculumStage(
                index=i,
                seq_len=length,
                end_fraction=frac,
                cp_degree=max(1, -(-length // max_tokens_per_rank)),
                cooldown=i >= cooldown_from,
            )
            for i, (length, frac) in enumerate(zip(lengths, fractions))
        )

    def stage_for_step(self, step: int) -> CurriculumStage:
        progress = step / max(1, self.total_steps)
        for stage in self.stages:
            if progress < stage.end_fraction:
                return stage
        return self.stages[-1]

    def is_transition(self, step: int) -> bool:
        return step > 0 and self.stage_for_step(step) is not self.stage_for_step(step - 1)

    def step_budget(self) -> dict[int, int]:
        """Steps spent at each context length.

        Useful as a sanity check that the long stages really are a small slice of
        the budget -- the property that makes the curriculum affordable.
        """
        budget: dict[int, int] = {}
        previous = 0.0
        for stage in self.stages:
            share = stage.end_fraction - previous
            budget[stage.seq_len] = int(round(share * self.total_steps))
            previous = stage.end_fraction
        return budget

    def __iter__(self):
        return iter(self.stages)

    def __repr__(self) -> str:
        return "ContextCurriculum(" + ", ".join(str(s) for s in self.stages) + ")"


def synthesize_long_context_document(
    documents: list[str],
    *,
    target_chars: int,
    question_every: int = 4,
) -> tuple[str, list[tuple[str, str]]]:
    """Build a long document whose questions require the whole window.

    Section 3.4: genuinely long, coherent sources are scarce, and length alone
    does not confer long-range capability.  The fix is to synthesise tasks by
    permuting and concatenating documents so the embedded questions can only be
    answered by attending to information scattered across the full context --
    training the mechanism at the intended scale instead of letting it degenerate
    into local pattern matching.

    Returns the assembled text and the list of (question, answer) pairs planted
    in it.
    """
    parts: list[str] = []
    qa: list[tuple[str, str]] = []
    total = 0
    for i, doc in enumerate(documents):
        key = f"KEY{i:04d}"
        value = f"VALUE{i * 7919 % 10000:04d}"
        parts.append(f"[fact {key} = {value}]\n{doc}")
        qa.append((f"what is the value of {key}?", value))
        total += len(doc)
        if total >= target_chars:
            break
    # Questions land after the facts they refer to, spaced so that answering the
    # last one requires reaching back to the very beginning.
    for j, (question, _) in enumerate(qa):
        if j % question_every == 0:
            parts.append(f"[question] {question}")
    return "\n\n".join(parts), qa
