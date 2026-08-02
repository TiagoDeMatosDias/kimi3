"""Speculative decoding for KDA (paper section 5.4.2).

KDA decoding has a different bottleneck from prefill: the challenge is not
extracting parallelism but managing the evolving recurrent state, which is
updated in place at every step.  That in-place update is a problem for
MTP-based speculative decoding -- if verification rejects some drafted tokens,
the state has already advanced past the last accepted one and cannot be trivially
rolled back.

Snapshotting the state at every draft position would allow rollback, but state
traffic would multiply, and at the large batch sizes typical of online serving
that cost dominates.

The observation that fixes it: the state after any accepted draft prefix is fully
determined by the *projected inputs* of the draft tokens, which are far smaller
than the state itself.  So cache only those projections, rebuild the states of
accepted tokens on chip, and write back the states of the verified and bonus
tokens.  Because the projection caches never leave the decode stage, prefix
caching and prefill/decode disaggregation operate on the same payload as in
non-speculative serving.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from kimi3.modules.kda_ref import kda_step

__all__ = ["DraftProjections", "SpeculativeKDAState", "verify_and_rebuild"]


@dataclass
class DraftProjections:
    """The small per-token projections cached instead of the state itself."""

    q: Tensor          # (draft, heads, dk)
    k: Tensor          # (draft, heads, dk)
    v: Tensor          # (draft, heads, dv)
    g: Tensor          # (draft, heads, dk)
    beta: Tensor       # (draft, heads)

    def __len__(self) -> int:
        return int(self.q.shape[0])

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.q, self.k, self.v, self.g, self.beta))

    def slice(self, n: int) -> "DraftProjections":
        return DraftProjections(self.q[:n], self.k[:n], self.v[:n], self.g[:n], self.beta[:n])


@dataclass
class SpeculativeKDAState:
    """Recurrent state plus the draft-window projection cache."""

    state: Tensor                                  # (batch, heads, dk, dv)
    projections: DraftProjections | None = None
    accepted: int = 0
    history: list[int] = field(default_factory=list)

    def state_bytes(self) -> int:
        return self.state.numel() * self.state.element_size()

    def cache_bytes(self) -> int:
        return self.projections.nbytes() if self.projections else 0


def verify_and_rebuild(
    committed: Tensor,
    projections: DraftProjections,
    n_accepted: int,
) -> tuple[Tensor, Tensor]:
    """Advance the state by exactly ``n_accepted`` drafted tokens.

    ``committed`` is the state as of the last verified token *before* the draft
    window.  Replaying the accepted projections from there is exact, so rejection
    costs nothing but a short replay -- no snapshot, no rollback.

    Returns ``(new_state, outputs)`` with outputs for the accepted tokens.
    """
    state = committed.clone()
    outs = []
    for i in range(n_accepted):
        out, state = kda_step(
            projections.q[i], projections.k[i], projections.v[i],
            projections.g[i], projections.beta[i], state,
        )
        outs.append(out)
    stacked = torch.stack(outs, dim=2) if outs else committed.new_zeros(
        committed.shape[0], committed.shape[1], 0, committed.shape[-1]
    )
    return state, stacked


def snapshot_cost_ratio(
    heads: int, dk: int, dv: int, draft_len: int
) -> float:
    """How much cheaper caching projections is than snapshotting the state.

    The state is ``heads * dk * dv`` per position; the projections are
    ``heads * (2 * dk + dv + dk + 1)``.  At the paper's shapes the ratio is large,
    which is exactly why the projection cache is the right thing to keep.
    """
    state_per_step = heads * dk * dv
    proj_per_step = heads * (2 * dk + dv + dk + 1)
    return (state_per_step * draft_len) / (proj_per_step * draft_len)
