"""Optimizers and schedules for Kimi K3 pre-training."""

from kimi3.optim.muon import Muon, build_optimizer, newton_schulz
from kimi3.optim.schedules import cosine_with_warmup, wsd_schedule

__all__ = ["Muon", "build_optimizer", "newton_schulz", "cosine_with_warmup", "wsd_schedule"]
