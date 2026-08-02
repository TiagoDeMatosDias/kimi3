"""Guard against code that is implemented, gated, and never called.

A component tested in isolation is tested exactly as hard whether or not anything
uses it, so a green suite proves nothing about reachability. In this repository
that let ``apply_qat`` set a flag nothing read, left ``reduce_scatter_grads``
without a caller while the docs described the bandwidth it saved, and let
``model.py``'s own docstring claim "an optional native vision pathway feeding the
same token stream" when ``kimi3/vision/`` was imported only by its own tests.

Most of what is unreachable here is unreachable *on purpose*: this repository
implements and gates the paper's components without assembling a distributed
trainer, an SFT/RL entry point, or a serving stack. ``docs/PAPER_MAP.md`` says so
in its status column. The point of pinning the set is that the column and the code
cannot drift apart -- adding an uncalled module fails, and wiring one up fails too
until both this list and the documentation are updated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from audit_reachability import audit  # noqa: E402

#: Unreachable from ``kimi3.train.pretrain`` and from every script. Each entry is
#: a deliberate scope boundary recorded in ``docs/PAPER_MAP.md``.
KNOWN_UNREACHABLE = {
    # No assembled distributed trainer. The paper's §5 machinery is gated
    # individually -- three of them under `torchrun` against a single-process
    # reference -- but `pretrain.py` is single-process and imports none of it.
    "kimi3.optim.muon_p2p",
    "kimi3.parallel",
    "kimi3.parallel.activation_mgr",
    "kimi3.parallel.groups",
    "kimi3.parallel.kcp",
    "kimi3.parallel.moonep",
    "kimi3.parallel.pipeline",
    "kimi3.parallel.zero",
    # No SFT or RL entry point. These are losses, schedulers and reward models as
    # pure functions: no main, no CLI, no optimizer step.
    "kimi3.posttrain",
    "kimi3.posttrain.sft",
    "kimi3.posttrain.xtml",
    "kimi3.posttrain.agentenv",
    "kimi3.posttrain.agentenv.sandbox",
    "kimi3.posttrain.rl",
    "kimi3.posttrain.rl.budget",
    "kimi3.posttrain.rl.grm",
    "kimi3.posttrain.rl.mopd",
    "kimi3.posttrain.rl.partial_rollout",
    # Serving library. No config binding and no server; nothing in training uses
    # a paged cache or a draft model.
    "kimi3.serve",
    "kimi3.serve.decode",
    "kimi3.serve.eagle3",
    "kimi3.serve.paged_cache",
    "kimi3.serve.prefix_cache",
    # MoonViT-V2 is built and gated against the paper's parameter count, but the
    # backbone builds no vision tower and accepts no image input, so this repo
    # trains text only. `model.py` claimed otherwise until this audit was written.
    "kimi3.vision",
    "kimi3.vision.moonvit",
    "kimi3.vision.packing",
    "kimi3.vision.projector",
    "kimi3.vision.synth",
}


@pytest.fixture(scope="module")
def report():
    return audit()


def test_no_new_unreachable_modules(report):
    found = {m["module"] for m in report["unreachable"]}
    new = found - KNOWN_UNREACHABLE
    assert not new, (
        "unreachable from every entry point, and not in KNOWN_UNREACHABLE: "
        f"{sorted(new)} -- wire it up, or add it with the reason it is library-only"
    )


def test_the_known_list_does_not_go_stale(report):
    """Wiring something up must update this list and PAPER_MAP, not pass quietly."""
    found = {m["module"] for m in report["unreachable"]}
    stale = KNOWN_UNREACHABLE - found
    assert not stale, f"now reachable, remove from KNOWN_UNREACHABLE: {sorted(stale)}"


def test_the_training_path_is_reachable(report):
    """Asserted positively: the two tests above are both satisfied by an empty walk."""
    unreachable = {m["module"] for m in report["unreachable"]}
    for core in (
        "kimi3.model",
        "kimi3.config",
        "kimi3.modules.kda",
        "kimi3.modules.mla",
        "kimi3.modules.moe",
        "kimi3.modules.attn_res",
        "kimi3.modules.router_qb",
        "kimi3.modules.situ_glu",
        "kimi3.optim.muon",
        "kimi3.train.loop",
        "kimi3.data.packing",
        "kimi3.quant.mxfp",
    ):
        assert core not in unreachable, f"{core} fell off the training path"
    assert report["reachable"] >= 40


def test_the_walk_resolves_relative_imports(report):
    assert report["reachable"] > len(KNOWN_UNREACHABLE)
