r"""Fused Triton kernels for the chunkwise KDA form (paper section 5.1.1).

The paper's FlashKDA decomposes the work exactly the way the recurrence's
structure demands, and this module mirrors that decomposition with two kernels:

* **Token-parallel stage** (:func:`_chunk_kernel`).  Everything that does not
  depend on the incoming recurrent state -- the cumulative decay, the rescaled
  queries and keys, the intra-chunk attention matrix ``A``, and the UT transform's
  ``U`` and ``W`` -- is computed for every ``(batch, head, chunk)`` independently.
  Grid size is ``b * h * n_chunks``, so this stage saturates the device.
* **Head-parallel recurrence.**  Only the state propagation is serial, and only
  along chunks: it walks the chunk axis carrying ``S``, which is where a naive
  implementation leaves the SMs idle and why the two stages are scheduled and
  tuned separately.  It stays in PyTorch here -- three small matmuls per chunk on
  tensors the first stage already materialised -- since fusing it buys nothing
  until the backward is fused too.

The lower-bounded decay of Eq. 5 is what makes the first stage possible at all:
with the cumulative log-decay over a tile confined to ``(tile * g_min, 0)``, the
reciprocal rescale ``K / Gamma`` fits in the working precision and *every* causal
tile -- diagonal ones included -- is a dense matrix multiply.  Kimi Linear's
unbounded decay forces an explicit position-pair path on the diagonal, which is
the intra-chunk bottleneck this removes.

Scope: the fused path implements the forward pass.  When gradients are required
the call transparently falls back to :func:`kimi3.modules.kda_ref.kda_chunkwise`,
which is the same mathematics in PyTorch and therefore differentiable; a
hand-written fused backward is left as future work and is not needed for the
correctness gates.  The fallback is silent by design -- the reference path is
always correct, so the kernel is strictly an optimisation.
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from kimi3.modules.kda_ref import kda_chunkwise

__all__ = ["kda_chunkwise_triton", "triton_available", "TRITON_IMPORT_ERROR"]

TRITON_IMPORT_ERROR: str | None = None

try:  # pragma: no cover - environment dependent
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception as exc:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    TRITON_IMPORT_ERROR = str(exc)


@functools.lru_cache(maxsize=1)
def triton_available() -> bool:
    """True when Triton is importable *and* a CUDA device is present."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


if _HAS_TRITON:

    @triton.jit
    def _tri_inverse(m, BC: tl.constexpr):
        """Invert ``I + M`` for strictly-lower-triangular ``M`` (unit diagonal).

        Forward substitution expressed without dynamic indexing: row ``i`` of the
        running inverse is updated from the rows above it, one step at a time.
        """
        rows = tl.arange(0, BC)
        inv = -m
        for i in range(1, BC):
            mask = rows == i
            row = tl.sum(tl.where(mask[:, None], inv, 0.0), 0)
            row = row + tl.sum(row[:, None] * inv, 0) * (rows < i)
            inv = tl.where(mask[:, None], row[None, :], inv)
        return inv + (rows[:, None] == rows[None, :]).to(inv.dtype)

    @triton.jit
    def _chunk_kernel(
        Q, K, V, G, BETA,
        A_out, U_out, W_out, QBAR_out, KTAIL_out, GLAST_out,
        NC: tl.constexpr, C: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr,
        BDK: tl.constexpr, BDV: tl.constexpr, BC: tl.constexpr,
    ):
        """Token-parallel stage, one program per (batch, head, chunk)."""
        pid = tl.program_id(0)
        chunk = pid % NC
        bh = pid // NC

        t = tl.arange(0, BC)
        dk = tl.arange(0, BDK)
        dv = tl.arange(0, BDV)
        t_ok = t < C
        dk_ok = dk < DK
        dv_ok = dv < DV

        base_k = (bh * NC + chunk) * C * DK
        base_v = (bh * NC + chunk) * C * DV
        off_k = base_k + t[:, None] * DK + dk[None, :]
        off_v = base_v + t[:, None] * DV + dv[None, :]
        mk = t_ok[:, None] & dk_ok[None, :]
        mv = t_ok[:, None] & dv_ok[None, :]

        q = tl.load(Q + off_k, mask=mk, other=0.0).to(tl.float32)
        k = tl.load(K + off_k, mask=mk, other=0.0).to(tl.float32)
        v = tl.load(V + off_v, mask=mv, other=0.0).to(tl.float32)
        g = tl.load(G + off_k, mask=mk, other=0.0).to(tl.float32)
        beta = tl.load(
            BETA + (bh * NC + chunk) * C + t, mask=t_ok, other=0.0
        ).to(tl.float32)

        # Inclusive cumulative log-decay within the chunk: log gamma^{1->r}.
        # cumsum along the token axis via a causal mask-matmul (C is small).
        causal = (t[:, None] >= t[None, :]) & t_ok[:, None] & t_ok[None, :]
        log_gamma = tl.sum(tl.where(causal[:, :, None], g[None, :, :], 0.0), 1)

        gamma = tl.exp(log_gamma)
        q_bar = q * gamma
        k_hat = k * tl.exp(-log_gamma)
        k_bar = k * gamma

        # Document resets are handled by the reference path (see the dispatcher
        # below), so within this kernel every position belongs to one segment.
        strict = t[:, None] > t[None, :]
        tril = t[:, None] >= t[None, :]

        m = tl.sum(k_bar[:, None, :] * k_hat[None, :, :], 2) * beta[:, None]
        m = tl.where(strict, m, 0.0)
        a = tl.sum(q_bar[:, None, :] * k_hat[None, :, :], 2)
        a = tl.where(tril, a, 0.0)

        # UT transform: U = (I+M)^-1 diag(beta) V, W = (I+M)^-1 diag(beta) Kbar.
        inv = _tri_inverse(m, BC)
        u = tl.sum(inv[:, :, None] * (beta[:, None] * v)[None, :, :], 1)
        w = tl.sum(inv[:, :, None] * (beta[:, None] * k_bar)[None, :, :], 1)

        tl.store(A_out + (bh * NC + chunk) * C * C + t[:, None] * C + t[None, :],
                 a, mask=t_ok[:, None] & t_ok[None, :])
        tl.store(U_out + off_v, u, mask=mv)
        tl.store(W_out + off_k, w, mask=mk)
        tl.store(QBAR_out + off_k, q_bar, mask=mk)

        log_last = tl.sum(tl.where(t_ok[:, None], g, 0.0), 0)
        k_tail = k * tl.exp(log_last[None, :] - log_gamma)
        tl.store(KTAIL_out + off_k, k_tail, mask=mk)
        tl.store(GLAST_out + (bh * NC + chunk) * DK + dk,
                 tl.exp(log_last), mask=dk_ok)


def _fused_forward(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
    chunk_size: int, initial_state: Tensor | None, reset_mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Run the two-stage fused path.  Assumes contiguous CUDA inputs."""
    b, h, t, dk = q.shape
    dv = v.shape[-1]
    c = chunk_size
    nc = -(-t // c)
    pad = nc * c - t
    if pad:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad))
        g = torch.nn.functional.pad(g, (0, 0, 0, pad))
        beta = torch.nn.functional.pad(beta, (0, pad))

    dev, dt = q.device, torch.float32
    a_out = torch.empty(b, h, nc, c, c, device=dev, dtype=dt)
    u_out = torch.empty(b, h, nc, c, dv, device=dev, dtype=dt)
    w_out = torch.empty(b, h, nc, c, dk, device=dev, dtype=dt)
    qbar = torch.empty(b, h, nc, c, dk, device=dev, dtype=dt)
    ktail = torch.empty(b, h, nc, c, dk, device=dev, dtype=dt)
    glast = torch.empty(b, h, nc, dk, device=dev, dtype=dt)

    grid = (b * h * nc,)
    _chunk_kernel[grid](
        q.contiguous(), k.contiguous(), v.contiguous(),
        g.contiguous(), beta.contiguous(),
        a_out, u_out, w_out, qbar, ktail, glast,
        NC=nc, C=c, DK=dk, DV=dv,
        BDK=_next_pow2(dk), BDV=_next_pow2(dv), BC=_next_pow2(c),
    )

    # Head-parallel recurrence.  Kept in PyTorch: it is three small matmuls per
    # chunk on tensors the first stage already materialised, and expressing it as
    # a second kernel buys nothing until the backward is fused too.
    state = (
        torch.zeros(b, h, dk, dv, device=dev, dtype=dt)
        if initial_state is None
        else initial_state.to(dt).clone()
    )
    outs = []
    for i in range(nc):
        v_tilde = u_out[:, :, i] - w_out[:, :, i] @ state
        outs.append(qbar[:, :, i] @ state + a_out[:, :, i] @ v_tilde)
        state = glast[:, :, i].unsqueeze(-1) * state + ktail[:, :, i].transpose(-1, -2) @ v_tilde

    out = torch.cat(outs, dim=2)
    return (out[:, :, :t] if pad else out), state


def kda_chunkwise_triton(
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
):
    """Drop-in replacement for :func:`kimi3.modules.kda_ref.kda_chunkwise`.

    Falls back to the reference implementation whenever the fused path does not
    apply: no CUDA, gradients required, document resets present, or an
    unsupported shape.  The fallback is not an error path -- the reference is the
    definition, and the kernel is an optimisation of it.
    """
    needs_grad = torch.is_grad_enabled() and any(
        x.requires_grad for x in (q, k, v, g, beta)
    )
    unsupported = (
        not triton_available()
        or not q.is_cuda
        or needs_grad
        or reset_mask is not None
        or return_chunk_states
        or dtype == torch.float64
    )
    if unsupported:
        return kda_chunkwise(
            q, k, v, g, beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            reset_mask=reset_mask,
            dtype=dtype,
            return_chunk_states=return_chunk_states,
        )
    return _fused_forward(q, k, v, g, beta, chunk_size, initial_state, reset_mask)
