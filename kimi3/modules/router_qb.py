r"""Quantile Balancing: auxiliary-loss-free MoE routing (section 2.3.3, appendices C-D).

K3 routes with a per-expert bias added to the score used for Top-k selection but
*excluded* from the mixture weights::

    s_i = sigmoid(W_r x_i)
    T_i = argtopk_k(s_i + b)            selection sees the bias
    p_ij = s_ij / sum_{r in T_i} s_ir   gradients do not

so ``b`` steers dispatch without distorting the optimisation of the router.

The question is how to set ``b``.  The usual loss-free rule nudges it by a fixed
step in the direction of the load error, ``b <- b + gamma * sign(target - load)``,
whose step size is a hyperparameter and whose equilibration is slow -- and at 896
experts per layer, slow equilibration means persistently imbalanced expert-parallel
training and undertrained experts.

Quantile Balancing instead jumps straight to the bias that *makes* each expert's
load equal to its target, in one forward pass.  Routing uses Top-(k+1) rather than
Top-k on the biased score: the first ``k`` entries are the routes actually taken,
and the ``(k+1)``-th is the cutoff ``alpha_i`` an expert must exceed to enter token
``i``'s Top-k.  Taking the cutoff from the routing itself avoids a separate
token-side quantile.  With the cutoffs fixed, the count of tokens routed to expert
``j`` under a candidate bias is monotone in the threshold, so setting that count to
the target ``q = mk/n`` makes the bias the ``(q+1)``-th largest margin
``s_ij - alpha_i``.  That is Eq. 14::

    bhat_j <- -quantile_{1-k/n}(s_{:,j} - alpha)
    b      <- bhat - mean(bhat)

Appendix C derives this as the exact coordinate minimiser of the dual of the
maximum-score balanced-assignment LP, which is why it needs no learning rate.

The update is applied on the *next* step -- a batch is never routed with a bias
derived from itself -- and the bias is frozen at inference.

Histogram estimation (appendix D)
---------------------------------
At scale the quantile spans millions of margins sharded across data-parallel ranks
and gradient-accumulation steps, so gathering them exactly is not viable.  Instead
each rank histograms the *required bias* ``r_ij = alpha_i - s_ij`` -- the bias that
would place expert ``j`` exactly at token ``i``'s cutoff -- into per-expert bins.
Counts are additive, so a single integer all-reduce yields the histogram of the
pooled global batch, and the estimate is the true global quantile up to the bin
width, not an average of per-rank quantiles.  Cost is ``n * B`` integers per layer
per step, independent of the token count.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor, nn

__all__ = ["QuantileBalancingRouter", "RouterOutput"]


class RouterOutput:
    """Routing decision plus everything the balancer needs for its next update."""

    __slots__ = ("indices", "weights", "scores", "cutoff", "n_tokens")

    def __init__(
        self,
        indices: Tensor,
        weights: Tensor,
        scores: Tensor,
        cutoff: Tensor,
        n_tokens: int,
    ):
        self.indices = indices        # (tokens, k) long
        self.weights = weights        # (tokens, k) float
        self.scores = scores          # (tokens, n_experts) raw sigmoid scores
        self.cutoff = cutoff          # (tokens,) the (k+1)-th biased score
        self.n_tokens = n_tokens


class QuantileBalancingRouter(nn.Module):
    bias: Tensor
    histogram: Tensor
    hist_lo: Tensor
    hist_width: Tensor
    token_count: Tensor
    load: Tensor

    def __init__(
        self,
        dim: int,
        n_experts: int,
        top_k: int,
        *,
        enabled: bool = True,
        bins: int = 1000,
        ema: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.enabled = enabled
        self.bins = bins
        self.ema = ema
        self.weight = nn.Parameter(torch.empty(n_experts, dim))
        nn.init.normal_(self.weight, std=dim**-0.5)

        # Buffers, not parameters: the bias is set by the balancing rule, never by
        # a gradient, and it is frozen at inference.
        self.register_buffer("bias", torch.zeros(n_experts))
        self.register_buffer("histogram", torch.zeros(n_experts, bins, dtype=torch.long))
        self.register_buffer("hist_lo", torch.zeros(()))
        self.register_buffer("hist_width", torch.zeros(()))
        self.register_buffer("token_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("load", torch.zeros(n_experts, dtype=torch.long))

    # -- routing -------------------------------------------------------------

    def forward(self, x: Tensor) -> RouterOutput:
        """``x`` is ``(tokens, dim)``; the caller flattens batch and sequence."""
        scores = torch.sigmoid(torch.nn.functional.linear(x.float(), self.weight.float()))
        biased = scores + self.bias

        # Top-(k+1): k routes plus the cutoff, in one selection.
        k1 = min(self.top_k + 1, self.n_experts)
        top_val, top_idx = torch.topk(biased, k1, dim=-1)
        indices = top_idx[:, : self.top_k]
        cutoff = (
            top_val[:, self.top_k]
            if k1 > self.top_k
            else top_val[:, -1].new_full((x.shape[0],), float("-inf"))
        )

        chosen = torch.gather(scores, 1, indices)
        weights = chosen / chosen.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        if self.training and self.enabled:
            self._accumulate(scores.detach(), cutoff.detach(), indices.detach())

        return RouterOutput(indices, weights.to(x.dtype), scores, cutoff, x.shape[0])

    # -- balancing -----------------------------------------------------------

    @torch.no_grad()
    def _accumulate(self, scores: Tensor, cutoff: Tensor, indices: Tensor) -> None:
        """Histogram the required bias ``r_ij = alpha_i - s_ij`` (appendix D)."""
        b_min = float(self.bias.min())
        b_max = float(self.bias.max())
        lo = b_min - 1.0
        width = (b_max - b_min + 2.0) / self.bins

        if int(self.token_count) == 0:
            self.hist_lo.fill_(lo)
            self.hist_width.fill_(width)
            self.histogram.zero_()
            self.load.zero_()
        lo = float(self.hist_lo)
        width = float(self.hist_width)

        required = cutoff.unsqueeze(1) - scores                  # (tokens, experts)
        idx = ((required - lo) / width).floor().long().clamp_(0, self.bins - 1)
        flat = idx + torch.arange(
            self.n_experts, device=idx.device
        ).unsqueeze(0) * self.bins
        self.histogram.view(-1).scatter_add_(
            0, flat.reshape(-1), torch.ones_like(flat.reshape(-1))
        )
        self.token_count += scores.shape[0]
        self.load += torch.bincount(indices.reshape(-1), minlength=self.n_experts)

    @torch.no_grad()
    def update_bias(self, group=None) -> Tensor:
        """Apply Eq. 14 from the pooled histogram.  Call once per optimizer step.

        Returns the new bias.  The single ``n * bins`` integer all-reduce here is
        the entire communication cost of load balancing.
        """
        if not self.enabled or int(self.token_count) == 0:
            return self.bias

        hist = self.histogram
        total = self.token_count.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(hist, group=group)
            dist.all_reduce(total, group=group)

        m = int(total)
        q = m * self.top_k / self.n_experts        # target load per expert
        cum = hist.cumsum(dim=1)
        target = torch.tensor(q, device=hist.device).ceil()

        # First bin whose cumulative count reaches the target load.
        reached = cum >= target
        bin_idx = torch.where(
            reached.any(dim=1),
            reached.float().argmax(dim=1),
            torch.full((self.n_experts,), self.bins - 1, device=hist.device, dtype=torch.long),
        )
        counts = hist.gather(1, bin_idx.unsqueeze(1)).squeeze(1).float()
        before = cum.gather(1, bin_idx.unsqueeze(1)).squeeze(1).float() - counts
        frac = torch.where(
            counts > 0,
            ((q - before) / counts.clamp_min(1.0)).clamp(0.0, 1.0),
            torch.zeros_like(counts),
        )
        b_hat = self.hist_lo + (bin_idx.float() + frac) * self.hist_width
        b_hat = b_hat - b_hat.mean()               # mean-centre, Eq. 14

        if self.ema > 0.0:
            b_hat = self.ema * self.bias + (1.0 - self.ema) * b_hat

        self.bias.copy_(b_hat)
        self.histogram.zero_()
        self.token_count.zero_()
        return self.bias

    @torch.no_grad()
    def update_bias_exact(self, scores: Tensor, cutoff: Tensor) -> Tensor:
        """Exact Eq. 14 on a materialised batch.  Test oracle for the histogram."""
        required = cutoff.unsqueeze(1) - scores
        qq = self.top_k / self.n_experts
        b_hat = torch.quantile(required.float(), qq, dim=0)
        b_hat = b_hat - b_hat.mean()
        self.bias.copy_(b_hat)
        return self.bias

    @torch.no_grad()
    def load_balance_stats(self) -> dict[str, float]:
        """Max/min load ratio and coefficient of variation over the last window."""
        load = self.load.float()
        if float(load.sum()) == 0:
            return {"max_min_ratio": 1.0, "cv": 0.0, "max_over_mean": 1.0}
        mean = load.mean()
        return {
            "max_min_ratio": float(load.max() / load.min().clamp_min(1.0)),
            "cv": float(load.std() / mean.clamp_min(1e-9)),
            "max_over_mean": float(load.max() / mean.clamp_min(1e-9)),
        }

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, experts={self.n_experts}, top_k={self.top_k}, "
            f"qb={self.enabled}, bins={self.bins}"
        )
