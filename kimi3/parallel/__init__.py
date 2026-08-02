"""Distributed systems co-designs (paper section 5)."""

from kimi3.parallel.groups import ParallelGroups, init_groups
from kimi3.parallel.kcp import KDAContextParallel, kcp_forward, prefix_scan_states
from kimi3.parallel.moonep import MoonEP, RedundancyPlan, plan_redundant_experts

__all__ = [
    "KDAContextParallel",
    "MoonEP",
    "ParallelGroups",
    "RedundancyPlan",
    "init_groups",
    "kcp_forward",
    "plan_redundant_experts",
    "prefix_scan_states",
]
