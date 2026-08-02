"""Training metrics.

Beyond loss, two families matter for K3 specifically: MoE load balance (is
Quantile Balancing doing its job, section 2.3.3) and the KDA decay statistics (is
the lower-bounded parameterisation staying inside its range, Eq. 5).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["RunningMean", "MetricLog", "expert_balance", "decay_stats"]


class RunningMean:
    def __init__(self, window: int = 100):
        self.window = window
        self.values: list[float] = []

    def add(self, value: float) -> None:
        self.values.append(value)
        if len(self.values) > self.window:
            self.values.pop(0)

    @property
    def mean(self) -> float:
        return sum(self.values) / len(self.values) if self.values else math.nan

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class MetricLog:
    """Append-only JSONL log plus an in-memory history for assertions."""

    path: Path | None = None
    history: list[dict] = field(default_factory=list)
    start: float = field(default_factory=time.time)

    def log(self, **kw) -> dict:
        record = {"wall": round(time.time() - self.start, 3), **kw}
        self.history.append(record)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
        return record

    def series(self, key: str) -> list[float]:
        return [r[key] for r in self.history if key in r]

    def smoothed(self, key: str, window: int = 10) -> list[float]:
        values = self.series(key)
        out = []
        for i in range(len(values)):
            lo = max(0, i - window + 1)
            chunk = values[lo : i + 1]
            out.append(sum(chunk) / len(chunk))
        return out


def expert_balance(model) -> dict[str, float]:
    """Aggregate load-balance statistics across every MoE layer."""
    ratios, cvs, over = [], [], []
    for router in model.model.routers():
        stats = router.load_balance_stats()
        ratios.append(stats["max_min_ratio"])
        cvs.append(stats["cv"])
        over.append(stats["max_over_mean"])
    if not ratios:
        return {}
    return {
        "balance/max_min_ratio": max(ratios),
        "balance/mean_cv": sum(cvs) / len(cvs),
        "balance/max_over_mean": max(over),
    }


def decay_stats(model) -> dict[str, float]:
    """Report the KDA retention factors actually in use.

    Eq. 5 guarantees ``alpha`` lies in ``(exp(g_min), 1)``; seeing where inside
    that range the model settles says how much history the linear layers retain.
    """
    from kimi3.modules.kda import KimiDeltaAttention

    mins, maxs, means = [], [], []
    for module in model.modules():
        if isinstance(module, KimiDeltaAttention):
            with_bias = module.alpha_bias.detach()
            scale = module.a_log.detach().exp().repeat_interleave(module.head_dim_k)
            g = module.cfg.g_min * (scale * with_bias).sigmoid()
            alpha = g.exp()
            mins.append(float(alpha.min()))
            maxs.append(float(alpha.max()))
            means.append(float(alpha.mean()))
    if not mins:
        return {}
    return {
        "kda/alpha_min": min(mins),
        "kda/alpha_max": max(maxs),
        "kda/alpha_mean": sum(means) / len(means),
    }
