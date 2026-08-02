r"""KDA Context Parallelism (paper section 5.1.2, Eq. 17).

Context parallelism means something different for linear attention than for
softmax attention.  Softmax attention has to exchange key-value blocks whose size
grows with sequence length.  Linear attention instead carries a *fixed-size*
recurrent state, so the communication can in principle be constant -- and for
vanilla linear attention it is: the recurrence is purely additive, so each rank
computes the state its own tokens generate starting from ``S = 0`` and the true
prefix state is just the sum over preceding ranks.

That trick does not work for KDA.  Eq. 1 updates the state as

    S_t = M_t S_{t-1} + beta_t k_t v_t^T ,    M_t = (I - beta_t k_t k_t^T) Diag(alpha_t)

so the delta rule applies a *token-dependent matrix* to the incoming state before
adding the current write.  What a local segment contributes therefore depends on
the state entering it, and cannot be recovered from the zero-start state alone.

KCP fixes this by decomposing each segment's effect into two quantities that are
both locally computable:

    M^{T_i<-1}_{[i]}   the cumulative transition of the segment's tokens
    Stilde^{T_i}_{[i]}  the state the segment generates starting from zero

after which Eq. 17 gives the state entering rank ``i+1`` as

    S_{[i+1]} = Stilde_{[i+1]} + M_{[i+1]} S_{[i]}

These rank-level updates compose associatively, so every rank recovers its own
incoming state with **one fixed-size all-gather** of ``(M, Stilde)`` followed by a
prefix scan -- communication independent of sequence length, and linear compute
scaling.  That is what makes million-token training tractable.

Both local quantities come out of the same tested chunkwise kernel: the
zero-start state is an ordinary local run, and the cumulative transition is the
*homogeneous* response, obtained by running the recurrence with ``v = 0`` and the
identity as the initial state.  Document resets need no special handling -- they
are already baked into both quantities by the reset mask.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor

from kimi3.modules.kda_ref import kda_chunkwise

__all__ = [
    "local_transition_and_state",
    "prefix_scan_states",
    "kcp_forward",
    "KDAContextParallel",
]


def local_transition_and_state(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = 16,
    reset_mask: Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ``(M, Stilde)`` for one rank's local token segment.

    ``M`` is ``(B, H, Dk, Dk)`` -- the cumulative transition of the segment -- and
    ``Stilde`` is ``(B, H, Dk, Dv)`` -- the state the segment generates from zero.
    Both depend only on local tokens, so they can be computed before any
    communication happens.
    """
    b, h, _, dk = k.shape
    dtype = dtype or (torch.float64 if k.dtype == torch.float64 else torch.float32)

    _, s_tilde = kda_chunkwise(
        k, k, v, g, beta,
        chunk_size=chunk_size, reset_mask=reset_mask, dtype=dtype,
    )

    # Homogeneous response: with no writes (v = 0) and S_0 = I, the state leaving
    # the segment is exactly the cumulative transition applied to the identity.
    eye = torch.eye(dk, dtype=dtype, device=k.device).expand(b, h, dk, dk).contiguous()
    zero_v = torch.zeros_like(k)
    _, m_cum = kda_chunkwise(
        k, k, zero_v, g, beta,
        chunk_size=chunk_size,
        initial_state=eye,
        reset_mask=reset_mask,
        dtype=dtype,
    )
    return m_cum, s_tilde


def prefix_scan_states(transitions: Tensor, zero_states: Tensor) -> Tensor:
    """Reconstruct the state *entering* every rank from the gathered fragments.

    ``transitions`` is ``(R, B, H, Dk, Dk)`` and ``zero_states`` is
    ``(R, B, H, Dk, Dv)``, both in rank order.  Returns ``(R, B, H, Dk, Dv)``
    where entry ``i`` is the state entering rank ``i`` -- so entry 0 is zero.

    The fold ``S <- M S + Stilde`` is the associative composition of Eq. 17.
    """
    n_ranks = transitions.shape[0]
    incoming = torch.zeros_like(zero_states)
    state = torch.zeros_like(zero_states[0])
    for i in range(n_ranks):
        incoming[i] = state
        state = transitions[i] @ state + zero_states[i]
    return incoming


def kcp_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = 16,
    reset_mask: Tensor | None = None,
    group=None,
    dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor]:
    """Run KDA over a sequence sharded across the context-parallel group.

    Each rank holds a contiguous slice of the sequence.  The single collective is
    a fixed-size ``all_gather`` of ``(M, Stilde)``; everything else is local.
    """
    dtype = dtype or (torch.float64 if k.dtype == torch.float64 else torch.float32)
    m_local, s_local = local_transition_and_state(
        k, v, g, beta, chunk_size=chunk_size, reset_mask=reset_mask, dtype=dtype
    )

    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size(group)
        rank = dist.get_rank(group)
        m_all = [torch.empty_like(m_local) for _ in range(world)]
        s_all = [torch.empty_like(s_local) for _ in range(world)]
        dist.all_gather(m_all, m_local.contiguous(), group=group)
        dist.all_gather(s_all, s_local.contiguous(), group=group)
        transitions = torch.stack(m_all, dim=0)
        zero_states = torch.stack(s_all, dim=0)
    else:
        world, rank = 1, 0
        transitions = m_local.unsqueeze(0)
        zero_states = s_local.unsqueeze(0)

    incoming = prefix_scan_states(transitions, zero_states)[rank]
    return kda_chunkwise(
        q, k, v, g, beta,
        chunk_size=chunk_size,
        initial_state=incoming,
        reset_mask=reset_mask,
        dtype=dtype,
    )


class KDAContextParallel:
    """Convenience wrapper carrying the group and chunk size.

    ``communication_volume`` reports the bytes exchanged per layer, which is the
    property worth asserting: it must not depend on the sequence length.
    """

    def __init__(self, group=None, chunk_size: int = 16):
        self.group = group
        self.chunk_size = chunk_size

    def __call__(self, q, k, v, g, beta, *, reset_mask=None, dtype=None):
        return kcp_forward(
            q, k, v, g, beta,
            chunk_size=self.chunk_size,
            reset_mask=reset_mask,
            group=self.group,
            dtype=dtype,
        )

    @staticmethod
    def communication_volume(
        batch: int, heads: int, dk: int, dv: int, world: int, itemsize: int = 4
    ) -> int:
        """Bytes each rank sends per KDA layer: ``(M, Stilde)``, gathered once.

        Independent of sequence length -- contrast with softmax-attention context
        parallelism, whose exchanged key-value blocks grow with it.
        """
        per_rank = batch * heads * (dk * dk + dk * dv) * itemsize
        return per_rank * world


def split_for_context_parallel(x: Tensor, world: int, rank: int, dim: int = 2) -> Tensor:
    """Take this rank's contiguous slice of a sequence-dimension tensor."""
    total = x.shape[dim]
    if total % world != 0:
        raise ValueError(f"sequence length {total} is not divisible by cp degree {world}")
    per = total // world
    return x.narrow(dim, rank * per, per).contiguous()
