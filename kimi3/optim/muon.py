r"""Per-Head Muon (paper section 2.5).

Muon orthogonalises the momentum of a matrix parameter before applying it, which
equalises the update scale across the matrix's singular directions.  K3 refines
this for attention projections: rather than treating ``W_q``, ``W_k`` and ``W_v``
as single matrices, it partitions the momentum along the head dimension and runs
Newton-Schulz on **each head's block separately**.

The reason is a scale-coupling problem.  Full-matrix orthogonalisation normalises
the matrix as a whole, so all heads share one update direction and one implied
scale.  Heads with large gradient or momentum magnitude dominate that shared
scale, and smaller-magnitude heads end up insufficiently normalised -- they
receive updates far below the size the optimiser intends.  Per-head
orthogonalisation gives every head its own normalisation, equalising update
scales across heads.  In practice this yields more balanced learning dynamics and
better stability at large scale, and it is *cheaper*: Newton-Schulz on tall,
narrow per-head blocks costs less than on the full projection matrix.

Everything that is not a matrix -- embeddings, norms, biases, the router -- uses
AdamW, as in Kimi K2.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch import Tensor

__all__ = ["Muon", "newton_schulz", "build_optimizer", "muon_param_groups"]

# Quintic Newton-Schulz coefficients (Jordan et al.); tuned so the iteration
# converges to an approximately orthogonal matrix in a handful of steps.
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximate the orthogonal polar factor of ``g``.

    Batched: a leading dimension is treated as independent matrices, which is
    exactly what per-head orthogonalisation needs.
    """
    assert g.ndim >= 2
    a, b, c = _NS_COEFFS
    x = g.to(torch.float32)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    # Normalise so the spectral radius is <= 1 before iterating.
    norm = x.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    x = x / norm
    for _ in range(steps):
        aa = x @ x.mT
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.mT
    return x.to(g.dtype)


def _orthogonalise(update: Tensor, steps: int, heads: int | None) -> Tensor:
    """Whole-matrix or per-head orthogonalisation of an update."""
    if heads is None or heads <= 1:
        return newton_schulz(update, steps)
    out_dim, in_dim = update.shape
    assert out_dim % heads == 0, (
        f"cannot split {out_dim} output channels into {heads} heads"
    )
    blocks = update.view(heads, out_dim // heads, in_dim)
    return newton_schulz(blocks, steps).view(out_dim, in_dim)


class Muon(torch.optim.Optimizer):
    """Muon for matrix parameters, AdamW for everything else.

    Parameter groups carry ``use_muon`` and, for attention projections,
    ``num_heads``.  A group with ``use_muon=False`` is handled by a standard
    decoupled-weight-decay Adam step.
    """

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_clip: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            weight_clip=weight_clip,
            use_muon=True,
            num_heads=None,
        )
        super().__init__(list(param_groups), defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", True):
                self._muon_group(group)
            else:
                self._adamw_group(group)
        return loss

    # -- the two update rules -------------------------------------------------

    def _muon_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        heads = group.get("num_heads")
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(grad)
            update = grad.add(buf, alpha=momentum) if group["nesterov"] else buf

            ortho = _orthogonalise(update, group["ns_steps"], heads)
            # Standard Muon scaling: keep the update's RMS comparable to Adam's
            # regardless of the matrix's aspect ratio.
            out_dim, in_dim = p.shape[-2], p.shape[-1]
            scale = math.sqrt(max(1.0, out_dim / in_dim))

            if group["weight_decay"]:
                p.mul_(1.0 - lr * group["weight_decay"])
            p.add_(ortho, alpha=-lr * scale)
            self._clip(p, group["weight_clip"])

    def _adamw_group(self, group: dict[str, Any]) -> None:
        lr = group.get("adamw_lr", group["lr"])
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            t = state["step"]
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            bc1 = 1 - beta1**t
            bc2 = 1 - beta2**t
            denom = (exp_avg_sq / bc2).sqrt_().add_(eps)
            if group["weight_decay"]:
                p.mul_(1.0 - lr * group["weight_decay"])
            p.addcdiv_(exp_avg / bc1, denom, value=-lr)

    @staticmethod
    def _clip(p: Tensor, threshold: float) -> None:
        """Kimi K2's weight clipping, carried into K3 (paper section 3.3).

        Rescales a parameter whose RMS exceeds the threshold, bounding the growth
        that drives attention-logit blow-ups without touching well-behaved
        weights.
        """
        if threshold <= 0:
            return
        rms = p.pow(2).mean().sqrt()
        if float(rms) > threshold:
            p.mul_(threshold / rms)


# ---------------------------------------------------------------------------
# Parameter grouping
# ---------------------------------------------------------------------------

#: Projections whose output dimension is laid out as ``heads x head_dim`` and are
#: therefore orthogonalised per head (paper section 2.5).
_PER_HEAD_SUFFIXES = ("q_proj", "k_proj", "v_proj", "q_up", "k_up", "v_up")


def _head_count(model, full_name: str) -> int | None:
    """Number of heads a projection's output splits into, or ``None``."""
    from kimi3.modules.kda import KimiDeltaAttention
    from kimi3.modules.mla import GatedMLA

    if not full_name.endswith(".weight"):
        return None
    module_path, attr = full_name[: -len(".weight")].rsplit(".", 1)
    if attr not in _PER_HEAD_SUFFIXES:
        return None
    owner = model
    for part in module_path.split("."):
        if not hasattr(owner, part):
            return None
        owner = getattr(owner, part)
    if isinstance(owner, (KimiDeltaAttention, GatedMLA)):
        return owner.num_heads
    return None


def muon_param_groups(model, optim_cfg) -> list[dict[str, Any]]:
    """Split a model's parameters into Muon and AdamW groups.

    Matrices go to Muon; attention projections additionally carry their head
    count so they are orthogonalised per head.  Embeddings, norms, biases, and
    the router weight go to AdamW -- they are not the multi-directional matrices
    Muon's geometry assumes.
    """
    per_head: dict[int, list] = {}
    matrices: list = []
    others: list = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.ndim == 2
        excluded = (
            "embed_tokens" in name
            or "lm_head" in name
            or "router" in name
            or name.endswith("bias")
            or ".weight" in name and p.ndim == 1
        )
        if not is_matrix or excluded:
            others.append(p)
            continue
        heads = _head_count(model, name) if optim_cfg.per_head else None
        if heads and p.shape[0] % heads == 0:
            per_head.setdefault(heads, []).append(p)
        else:
            matrices.append(p)

    groups: list[dict[str, Any]] = []
    if matrices:
        groups.append({"params": matrices, "use_muon": True, "num_heads": None})
    for heads, params in sorted(per_head.items()):
        groups.append({"params": params, "use_muon": True, "num_heads": heads})
    if others:
        groups.append({"params": others, "use_muon": False, "num_heads": None})
    return groups


def build_optimizer(model, optim_cfg) -> Muon:
    return Muon(
        muon_param_groups(model, optim_cfg),
        lr=optim_cfg.lr,
        adamw_lr=optim_cfg.adamw_lr,
        momentum=optim_cfg.muon_momentum,
        nesterov=optim_cfg.muon_nesterov,
        ns_steps=optim_cfg.newton_schulz_steps,
        weight_decay=optim_cfg.weight_decay,
        betas=optim_cfg.betas,
        eps=optim_cfg.eps,
        weight_clip=optim_cfg.weight_clip,
    )
