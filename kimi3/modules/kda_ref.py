r"""Reference implementations of Kimi Delta Attention (paper section 2.1.1).

Two oracles live here.  ``kda_recurrent`` is the literal transcription of Eq. 1
and is the ground truth for every other path.  ``kda_chunkwise`` is the parallel
form of Eqs. 3-4 and is what the module and the Triton kernel implement.

Derivation of the chunkwise form
--------------------------------
Inside a chunk of length ``C`` with incoming state ``S_0``, Eq. 1 reads

    S_r = (I - b_r k_r k_r^T) Diag(a_r) S_{r-1} + b_r k_r v_r^T .

Let ``T_r = Diag(gamma^{1->r})`` be the cumulative channel-wise decay from the
chunk start, and substitute ``S_r = T_r Shat_r`` (so ``Shat_0 = S_0``).  Since
``Diag(a_r) T_{r-1} = T_r``:

    T_r Shat_r = (I - b_r k_r k_r^T) T_r Shat_{r-1} + b_r k_r v_r^T
    Shat_r     = Shat_{r-1} + b_r khat_r (v_r - Shat_{r-1}^T kbar_r)^T

with the two rescaled keys

    khat_r = k_r / gamma^{1->r}      (this is the ``K / Gamma`` of Eq. 4)
    kbar_r = k_r * gamma^{1->r} .

Reading out, ``o_i = S_i^T q_i = Shat_i^T (gamma^{1->i} * q_i)``, which is the
``Gamma * Q`` of Eq. 4.  Expanding ``Shat_i = Shat_0 + sum_{r<=i} khat_r Vt_r^T``
with ``Vt_r = b_r (v_r - Shat_{r-1}^T kbar_r)`` gives exactly

    O = (Gamma * Q) S_0 + A Vt,     A = Tril[(Q * Gamma)(K / Gamma)^T] .

``Vt`` itself satisfies a linear system.  Substituting
``Shat_{r-1} = Shat_0 + sum_{s<r} khat_s Vt_s^T``:

    Vt_r = b_r v_r - b_r S_0^T kbar_r - b_r sum_{s<r} (kbar_r . khat_s) Vt_s

so with ``M = tril(Diag(b) Kbar Khat^T, -1)`` (strictly lower triangular),

    (I + M) Vt = Diag(b) (V - Kbar S_0)

which is the UT transform: ``U = (I+M)^{-1} Diag(b) V``,
``W = (I+M)^{-1} Diag(b) Kbar``, and ``Vt = U - W S_0`` as stated in the paper.
``I + M`` is unit lower triangular, so the solve is exact and cheap.

The state leaving the chunk is

    S_C = Diag(gamma^{1->C}) S_0 + sum_r (gamma^{r+1->C} * k_r) Vt_r^T ,

where every decay factor is a product of retention factors and therefore <= 1.

Numerical range
---------------
Only ``khat = k / gamma^{1->r}`` grows.  With the lower-bounded decay of Eq. 5
each log-decay lies in ``(g_min, 0)``, so over a tile of ``tile`` positions the
cumulative log-decay lies in ``(tile * g_min, 0)`` and the reciprocal is bounded
by ``exp(-tile * g_min)``.  At the paper's ``g_min = -5`` and 16-token tiles that
is ``exp(80) = 5.5e34``, inside the BF16 range -- which is precisely why K3 can
compute *every* causal tile, diagonal ones included, with dense Tensor-Core
matrix multiplications (Figure 3b).  Choosing a chunk larger than the safe tile
in low precision overflows; :func:`safe_chunk_size` computes the bound.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "kda_recurrent",
    "kda_chunkwise",
    "kda_step",
    "safe_chunk_size",
    "max_reciprocal_decay",
]

_DTYPE_MAX = {
    torch.float64: 1.7976931348623157e308,
    torch.float32: 3.4028234663852886e38,
    torch.bfloat16: 3.3895313892515355e38,
    torch.float16: 65504.0,
}


def max_reciprocal_decay(g_min: float, tile: int) -> float:
    """Largest value ``1 / gamma`` can take over ``tile`` positions."""
    return math.exp(-g_min * tile)


def safe_chunk_size(g_min: float, dtype: torch.dtype, *, headroom: float = 1e3) -> int:
    """Largest tile whose reciprocal cumulative decay still fits ``dtype``.

    ``headroom`` reserves room for the subsequent matrix multiply.  At
    ``g_min = -5`` this returns 16 for bfloat16 and float32 -- the paper's tile.
    """
    limit = _DTYPE_MAX[dtype] / headroom
    return max(1, int(math.log(limit) / -g_min))


def _as_float(*tensors: Tensor, dtype: torch.dtype) -> tuple[Tensor, ...]:
    return tuple(t.to(dtype) for t in tensors)


def _segment_ids(reset_mask: Tensor | None, batch: int, length: int, device) -> Tensor:
    """Document index within a chunk, counted from the chunk's own first token.

    ``seg[r]`` is the number of document starts in ``[0, r]`` *inclusive*, so a
    token that begins a document has ``seg >= 1`` and therefore cannot read the
    state carried in from the previous chunk -- matching the recurrence, which
    clears the state before that token's update.
    """
    if reset_mask is None:
        return torch.zeros(batch, length, dtype=torch.long, device=device)
    return reset_mask.long().cumsum(dim=-1)


def kda_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    initial_state: Tensor | None = None,
    reset_mask: Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """Literal Eq. 1 recurrence.  The ground truth for every other KDA path.

    Args:
        q, k: ``(B, H, T, Dk)``     queries and keys (already L2-normalised).
        v: ``(B, H, T, Dv)``        values.
        g: ``(B, H, T, Dk)``        channel-wise *log* decay, ``g <= 0``.
        beta: ``(B, H, T)``         delta-rule write strength in ``(0, 1)``.
        initial_state: ``(B, H, Dk, Dv)`` state entering the sequence.
        reset_mask: ``(B, T)`` bool; ``True`` marks the first token of a new
            document, where the recurrent state is cleared.

    Returns:
        ``(output, final_state)`` with output ``(B, H, T, Dv)``.
    """
    qf, kf, vf, gf, bf = _as_float(q, k, v, g, beta, dtype=dtype)
    b, h, t, dk = qf.shape
    dv = vf.shape[-1]
    state = (
        torch.zeros(b, h, dk, dv, dtype=dtype, device=q.device)
        if initial_state is None
        else initial_state.to(dtype).clone()
    )
    if t == 0:
        return vf.new_zeros(b, h, 0, dv), state

    outputs = []
    for i in range(t):
        if reset_mask is not None:
            r = reset_mask[:, i].view(b, 1, 1, 1)
            state = torch.where(r, torch.zeros_like(state), state)
        alpha = gf[:, :, i].exp()                       # (b, h, dk)
        state = alpha.unsqueeze(-1) * state             # Diag(alpha) S
        ki = kf[:, :, i]                                # (b, h, dk)
        bi = bf[:, :, i].unsqueeze(-1)                  # (b, h, 1)
        # (I - beta k k^T) S + beta k v^T  ==  S + beta k (v - S^T k)^T
        sk = torch.einsum("bhd,bhdv->bhv", ki, state)   # S^T k
        delta = bi * (vf[:, :, i] - sk)                 # (b, h, dv)
        state = state + ki.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append(torch.einsum("bhd,bhdv->bhv", qf[:, :, i], state))
    return torch.stack(outputs, dim=2), state


def kda_step(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Single-token update, used during decoding.

    ``q, k, g`` are ``(B, H, Dk)``, ``v`` is ``(B, H, Dv)``, ``beta`` is ``(B, H)``.
    """
    state = g.exp().unsqueeze(-1) * state
    sk = torch.einsum("bhd,bhdv->bhv", k, state)
    delta = beta.unsqueeze(-1) * (v - sk)
    state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
    out = torch.einsum("bhd,bhdv->bhv", q, state)
    return out, state


def kda_chunkwise(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = 16,
    initial_state: Tensor | None = None,
    reset_mask: Tensor | None = None,
    dtype: torch.dtype | None = None,
    return_chunk_states: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, list[Tensor]]:
    """Chunkwise parallel form of Eqs. 3-4.

    Mathematically identical to :func:`kda_recurrent`; parallel within a chunk and
    sequential across chunks.  ``chunk_size`` should not exceed
    :func:`safe_chunk_size` for the working dtype -- see the module docstring.

    ``return_chunk_states`` additionally yields the state entering each chunk,
    which KDA Context Parallelism uses to validate its prefix scan.
    """
    dtype = dtype or (torch.float64 if q.dtype == torch.float64 else torch.float32)
    qf, kf, vf, gf, bf = _as_float(q, k, v, g, beta, dtype=dtype)
    b, h, t, dk = qf.shape
    dv = vf.shape[-1]
    device = q.device

    state = (
        torch.zeros(b, h, dk, dv, dtype=dtype, device=device)
        if initial_state is None
        else initial_state.to(dtype).clone()
    )
    # Pad to a whole number of chunks.  The padding carries beta = 0 (no write)
    # and g = 0 (no decay), so it is exactly a no-op on the recurrent state.
    n_chunks = -(-t // chunk_size)
    pad = n_chunks * chunk_size - t
    if pad:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, pad))
        if reset_mask is not None:
            reset_mask = F.pad(reset_mask, (0, pad), value=False)

    c = chunk_size
    q_c = qf.view(b, h, n_chunks, c, dk)
    k_c = kf.view(b, h, n_chunks, c, dk)
    v_c = vf.view(b, h, n_chunks, c, dv)
    g_c = gf.view(b, h, n_chunks, c, dk)
    b_c = bf.view(b, h, n_chunks, c)

    # ---- token-parallel stage --------------------------------------------
    # Everything that does not depend on the incoming state is computed for all
    # chunks at once; this is the split the fused kernel schedules separately
    # from the recurrence (paper section 5.1.1).

    # Cumulative log-decay from each chunk's start, inclusive: log gamma^{1->r}.
    log_gamma = g_c.cumsum(dim=3)
    gamma = log_gamma.exp()                         # <= 1
    gamma_inv = (-log_gamma).exp()                  # >= 1, <= exp(-c * g_min)

    q_bar = q_c * gamma                             # Q * Gamma
    k_hat = k_c * gamma_inv                         # K / Gamma
    k_bar = k_c * gamma                             # K * Gamma

    # Document segmentation inside each chunk: positions in different documents
    # must not interact, and only the leading segment may read the carried state.
    seg = _segment_ids(reset_mask, b, n_chunks * c, device).view(b, n_chunks, c)
    seg = seg - seg[:, :, :1]
    if reset_mask is not None:
        seg = seg + reset_mask.view(b, n_chunks, c)[:, :, :1].long()
    same_seg = (seg[:, :, :, None] == seg[:, :, None, :]).unsqueeze(1)
    carry_ok = (seg == 0).to(dtype)[:, None, :, :, None]        # (b,1,nc,c,1)
    last_seg = seg[:, :, -1:]                                   # (b,nc,1)
    in_last = (seg == last_seg).to(dtype)[:, None, :, :, None]
    keep = (last_seg == 0).to(dtype)[:, None, :, :, None]       # (b,1,nc,1,1)

    causal = torch.ones(c, c, dtype=torch.bool, device=device).tril()
    strict = causal & ~torch.eye(c, dtype=torch.bool, device=device)

    m = (b_c.unsqueeze(-1) * (k_bar @ k_hat.transpose(-1, -2))) * (strict & same_seg)
    a = (q_bar @ k_hat.transpose(-1, -2)) * (causal & same_seg)

    # UT transform, both right-hand sides in one triangular solve:
    #   U = (I+M)^-1 Diag(beta) V ,   W = (I+M)^-1 Diag(beta) Kbar
    # so that Vt = U - W S_0, with S_0 supplied per chunk by the recurrence.
    # I + M is unit lower triangular, so the solve is exact.
    rhs = torch.cat(
        [b_c.unsqueeze(-1) * v_c, b_c.unsqueeze(-1) * (carry_ok * k_bar)], dim=-1
    )
    uw = torch.linalg.solve_triangular(m, rhs, upper=False, unitriangular=True)
    u_mat, w_mat = uw[..., :dv], uw[..., dv:]

    log_tail = log_gamma[:, :, :, -1:] - log_gamma  # log gamma^{r+1->C} <= 0
    k_tail = (k_c * log_tail.exp() * in_last).transpose(-1, -2)
    gamma_last = gamma[:, :, :, -1].unsqueeze(-1)   # (b,h,nc,dk,1)

    # ---- head-parallel recurrence: the only sequential part ---------------
    outputs = []
    chunk_states: list[Tensor] = []
    for i in range(n_chunks):
        if return_chunk_states:
            chunk_states.append(state.clone())
        v_tilde = u_mat[:, :, i] - w_mat[:, :, i] @ state
        outputs.append(
            carry_ok[:, :, i] * (q_bar[:, :, i] @ state) + a[:, :, i] @ v_tilde
        )
        state = keep[:, :, i] * (gamma_last[:, :, i] * state) + k_tail[:, :, i] @ v_tilde

    out = torch.cat(outputs, dim=2)
    if pad:
        out = out[:, :, :t]
    if return_chunk_states:
        return out, state, chunk_states
    return out, state
