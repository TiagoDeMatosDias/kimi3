r"""Block Attention Residuals (paper section 2.2, Eqs. 8-10).

A standard residual stream compresses everything a network has computed into one
vector per position and hands it to the next layer -- a depth-wise bottleneck
directly analogous to the hidden state of an RNN over time.  Attention Residuals
apply the transformer's own fix to depth: layer ``l`` *attends* over the outputs
of all preceding layers instead of accumulating them uniformly.

    q_l  = w_l                                  learned pseudo-query, per layer
    k_i  = v_i = f_i(h_i),   k_0 = v_0 = h_1    the embedding is always a source
    phi(q, k) = exp(q^T RMSNorm(k))             RMSNorm stops a layer with large
    alpha_{i->l} = phi(q_l, k_i) / sum_j phi     outputs from dominating
    h_l  = sum_i alpha_{i->l} v_i               Eq. 9

Note what this replaces: ``h_l`` is the mixture itself, not "previous state plus
something".  Uniform accumulation is one particular setting of ``alpha``.

The full form costs ``O(L^2 d)`` arithmetic -- affordable at ``L < 100`` -- but
``O(Ld)`` memory, which is not, once every layer output must stay resident across
pipeline stages.  The block form fixes that: partition ``L`` layers into ``N``
blocks, reduce each block to a single summed representation ``b_n``, and attend
over block representations plus the running partial sum of the current block.
Memory drops from ``O(Ld)`` to ``O(Nd)``.  For K3, ``N = 8`` blocks of 12 layers
(the last partial), giving 9 sources once the embedding is counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from kimi3.modules.norm import rms_norm

__all__ = ["AttentionResiduals", "AttnResState"]


@dataclass
class AttnResState:
    """Sources visible to the next sublayer.

    ``blocks[0]`` is the token embedding (``b_0 = h_1``), followed by one entry per
    completed block.  ``partial`` is the running sum inside the current block.
    """

    blocks: list[Tensor] = field(default_factory=list)
    partial: Tensor | None = None
    units_in_block: int = 0

    def sources(self) -> list[Tensor]:
        return self.blocks if self.partial is None else [*self.blocks, self.partial]

    def detach(self) -> "AttnResState":
        return AttnResState(
            blocks=[b.detach() for b in self.blocks],
            partial=None if self.partial is None else self.partial.detach(),
            units_in_block=self.units_in_block,
        )


class AttentionResiduals(nn.Module):
    """Owns the per-unit pseudo-queries and the block bookkeeping.

    ``n_units`` counts the addressing units: sublayers when
    ``granularity="sublayer"`` (Figure 2 draws a residual arrow per module), or
    decoder layers otherwise.  ``block_units`` is the block size measured in the
    same unit.
    """

    def __init__(
        self,
        dim: int,
        n_units: int,
        block_units: int,
        *,
        eps: float = 1e-6,
        full: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.n_units = n_units
        self.block_units = block_units
        self.eps = eps
        self.full = full
        # One learned pseudo-query per unit, plus one extra for the final
        # aggregation over all block representations.
        self.queries = nn.Parameter(torch.zeros(n_units + 1, dim))
        self.key_norm_weight = nn.Parameter(torch.ones(dim))

    def init_state(self, embedding: Tensor) -> AttnResState:
        """``b_0 = h_1``: the token embedding is always an available source."""
        return AttnResState(blocks=[embedding], partial=None, units_in_block=0)

    def mix(self, state: AttnResState, unit_idx: int) -> Tensor:
        """Eq. 9 -- the representation handed to unit ``unit_idx``."""
        sources = state.sources()
        if len(sources) == 1:
            return sources[0]
        stacked = torch.stack(sources, dim=0)                     # (n, b, t, d)
        keys = rms_norm(stacked, self.key_norm_weight, self.eps)
        query = self.queries[unit_idx]                            # (d,)
        scores = torch.einsum("nbtd,d->nbt", keys, query)
        weights = torch.softmax(scores.float(), dim=0).to(stacked.dtype)
        return torch.einsum("nbt,nbtd->btd", weights, stacked)

    def add_output(self, state: AttnResState, output: Tensor) -> AttnResState:
        """Fold a unit's output into the current block's partial sum, rolling the
        block over when it is full."""
        state.partial = output if state.partial is None else state.partial + output
        state.units_in_block += 1
        if state.units_in_block >= self.block_units:
            state.blocks.append(state.partial)
            state.partial = None
            state.units_in_block = 0
        return state

    def finalize(self, state: AttnResState) -> Tensor:
        """Aggregate every block representation for the output layer."""
        if state.partial is not None:
            state.blocks.append(state.partial)
            state.partial = None
            state.units_in_block = 0
        return self.mix(state, self.n_units)

    def attention_weights(self, state: AttnResState, unit_idx: int) -> Tensor:
        """Expose ``alpha`` for analysis: which depths a unit actually reads."""
        sources = state.sources()
        stacked = torch.stack(sources, dim=0)
        keys = rms_norm(stacked, self.key_norm_weight, self.eps)
        scores = torch.einsum("nbtd,d->nbt", keys, self.queries[unit_idx])
        return torch.softmax(scores.float(), dim=0)

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, units={self.n_units}, block_units={self.block_units}, "
            f"full={self.full}"
        )


class FullAttentionResiduals(AttentionResiduals):
    """The unblocked ``O(L^2 d)`` form of Eqs. 8-9, used as a test oracle.

    Every unit output is kept as its own source, so ``block_units = 1`` recovers
    this behaviour from the block implementation -- which is exactly the
    equivalence the test suite asserts.
    """

    def __init__(self, dim: int, n_units: int, *, eps: float = 1e-6):
        super().__init__(dim, n_units, block_units=1, eps=eps, full=True)
