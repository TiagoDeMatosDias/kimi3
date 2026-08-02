"""Learning-rate schedules (paper section 3.2).

K3's scaling-law study compares cosine decay against Warmup-Stable-Decay under an
independent hyperparameter search for each -- comparing them under one shared set
would unfairly favour whichever schedule those hyperparameters suit.  Under their
respective optima, cosine consistently reaches a lower final loss, so cosine with
a 1% linear warmup is the default.  WSD is kept for the ablation.
"""

from __future__ import annotations

import math

__all__ = ["cosine_with_warmup", "wsd_schedule", "lr_lambda_for"]


def cosine_with_warmup(
    step: int, total_steps: int, *, warmup_ratio: float = 0.01, min_lr_ratio: float = 0.1
) -> float:
    """Multiplier in ``[min_lr_ratio, 1]``."""
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def wsd_schedule(
    step: int,
    total_steps: int,
    *,
    warmup_ratio: float = 0.01,
    decay_ratio: float = 0.1,
    min_lr_ratio: float = 0.1,
) -> float:
    """Warmup-Stable-Decay: constant through the middle, decayed at the end."""
    warmup = max(1, int(total_steps * warmup_ratio))
    decay_start = int(total_steps * (1.0 - decay_ratio))
    if step < warmup:
        return (step + 1) / warmup
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)


def lr_lambda_for(optim_cfg, total_steps: int):
    """Return a ``step -> multiplier`` callable for the configured schedule."""
    if optim_cfg.schedule == "wsd":
        return lambda s: wsd_schedule(
            s,
            total_steps,
            warmup_ratio=optim_cfg.warmup_ratio,
            min_lr_ratio=optim_cfg.min_lr_ratio,
        )
    return lambda s: cosine_with_warmup(
        s,
        total_steps,
        warmup_ratio=optim_cfg.warmup_ratio,
        min_lr_ratio=optim_cfg.min_lr_ratio,
    )
