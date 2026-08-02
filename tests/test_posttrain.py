"""Phase 7 gates for the post-training framework (paper section 4)."""

from __future__ import annotations

import pytest
import torch

from kimi3.data.tokenizer import ByteTokenizer
from kimi3.posttrain.agentenv import LocalSandbox, SandboxPool, SandboxState
from kimi3.posttrain.rl.budget import (
    DOMAINS,
    EFFORTS,
    BudgetController,
    EffortSchedule,
    effort_experts,
)
from kimi3.posttrain.rl.grm import AgenticGRM, Candidate, Rubric, tournament
from kimi3.posttrain.rl.mopd import MOPDConfig, multi_teacher_reward, opd_reward
from kimi3.posttrain.rl.partial_rollout import (
    PartialRolloutScheduler,
    staleness_regularizer,
)
from kimi3.posttrain.sft import SFTConfig, build_sft_example
from kimi3.posttrain.xtml import Conversation, Message, ToolCall


# --- partial rollout --------------------------------------------------------


def test_pauses_once_lambda_of_trajectories_finish() -> None:
    sched = PartialRolloutScheduler(n_prompts=4, k_samples=4, lam=0.5)
    sched.start_iteration(new_prompts=[0, 1, 2, 3])
    assert not sched.should_pause()
    for i, traj in enumerate(sched.active.values()):
        if i < 8:
            traj.done = True
    assert sched.should_pause()


def test_paused_trajectories_resume_first() -> None:
    """Prioritising resumption stops long trajectories from being starved by a
    stream of fresh short ones."""
    sched = PartialRolloutScheduler(n_prompts=2, k_samples=2, lam=0.5)
    sched.start_iteration(new_prompts=[0, 1])
    for i, traj in enumerate(sched.active.values()):
        traj.done = i < 2
    paused = sched.pause_remaining()
    assert len(paused) == 2

    resumed = sched.start_iteration(new_prompts=[2])
    assert {t.key for t in resumed[:2]} == {t.key for t in paused}


def test_stragglers_do_not_block_optimisation() -> None:
    """The point of partial rollout: a completed prompt group is dispatched even
    while another trajectory runs on."""
    sched = PartialRolloutScheduler(n_prompts=2, k_samples=2, lam=0.5)
    sched.start_iteration(new_prompts=[0, 1])
    for traj in sched.active.values():
        if traj.prompt_id == 0:
            traj.done = True
    ready = sched.harvest()
    assert len(ready) == 1 and all(t.prompt_id == 0 for t in ready[0])
    assert len(sched.active) == 2, "the straggler group stays active"


def test_trajectory_spans_iterations_and_tracks_staleness() -> None:
    sched = PartialRolloutScheduler(n_prompts=1, k_samples=1, lam=0.5)
    (traj,) = sched.start_iteration(new_prompts=[0])
    traj.tokens += [1, 2]
    traj.token_iteration += [sched.iteration] * 2
    sched.pause_remaining()
    sched.start_iteration()
    traj.tokens += [3]
    traj.token_iteration += [sched.iteration]
    assert traj.staleness(sched.iteration) == [1, 1, 0]


def test_staleness_regularizer_is_per_token_and_bounded() -> None:
    new = torch.tensor([[-1.0, -2.0, -0.5]])
    old = torch.tensor([[-1.0, -9.0, -0.4]])       # one wildly off-policy token
    reg = staleness_regularizer(new, old, epsilon=0.2)
    assert torch.isfinite(reg)
    assert float(reg) <= 0.2


def test_lambda_must_be_a_proper_fraction() -> None:
    with pytest.raises(ValueError, match="lambda"):
        PartialRolloutScheduler(n_prompts=1, k_samples=1, lam=1.0)


# --- reasoning-effort budget ------------------------------------------------


def test_nine_experts() -> None:
    """Three domains crossed with three effort levels (section 4.1.2)."""
    experts = effort_experts()
    assert len(experts) == 9
    assert len(DOMAINS) == 3 and len(EFFORTS) == 3


def test_effort_levels_are_defined_once() -> None:
    """The chat template owns the effort vocabulary; RL selects among its levels.

    These used to be three independent tuples, so a level added to the wire
    format could silently fail to produce a teacher or a budget stage.
    """
    from kimi3.posttrain.rl.mopd import MOPDConfig
    from kimi3.posttrain.xtml import EFFORT_LEVELS, K3_SUPPORTED_EFFORT

    assert EFFORTS is K3_SUPPORTED_EFFORT
    assert MOPDConfig().efforts is EFFORTS
    assert set(EFFORTS) < set(EFFORT_LEVELS), "the schema reserves 'medium'"
    assert {e for _, e in effort_experts()} == set(EFFORTS)


def test_over_budget_overrides_the_task_reward() -> None:
    ctrl = BudgetController(base_budgets={"p": 100}, tau=2.0)
    ok, exceeded = ctrl.apply("p", 1.0, thinking_tokens=150)
    assert ok == 1.0 and not exceeded
    bad, exceeded = ctrl.apply("p", 1.0, thinking_tokens=250)
    assert bad == -1.0 and exceeded, "a correct but over-long answer is not rewarded"


def test_budget_is_per_problem() -> None:
    ctrl = BudgetController(base_budgets={"easy": 50, "hard": 500}, tau=2.0)
    assert ctrl.threshold("easy") == 100
    assert ctrl.threshold("hard") == 1000
    with pytest.raises(KeyError, match="cold-start"):
        ctrl.threshold("unknown")


def test_general_and_agentic_tasks_count_different_tokens() -> None:
    """General tasks count thinking tokens; agentic tasks count cumulative
    output, including tool-call arguments."""
    general = BudgetController(base_budgets={"p": 10}, tau=1.0, count_mode="thinking")
    agentic = BudgetController(base_budgets={"p": 10}, tau=1.0, count_mode="output")
    assert general.token_count(thinking_tokens=5, output_tokens=99) == 5
    assert agentic.token_count(thinking_tokens=5, output_tokens=99) == 99


def test_effort_schedule_anneals_downward() -> None:
    sched = EffortSchedule()
    assert sched.is_monotone()
    assert sched.tau_for("max") > sched.tau_for("high") > sched.tau_for("low")


def test_max_budget_variant_still_caps() -> None:
    """Even the max-budget stage caps the maximum, to suppress overthinking."""
    sched = EffortSchedule(hard_cap=500)
    ctrl = sched.controller("max", {"p": 1000})
    assert ctrl.threshold("p") == 500


def test_lower_effort_yields_shorter_trajectories() -> None:
    sched = EffortSchedule()
    budgets = {"p": 100}
    lengths = [150, 400, 900]
    accepted = {
        effort: sum(
            1 for n in lengths
            if not sched.controller(effort, budgets).apply("p", 1.0, thinking_tokens=n)[1]
        )
        for effort in ("low", "high", "max")
    }
    assert accepted["low"] <= accepted["high"] <= accepted["max"]


# --- agentic GRM ------------------------------------------------------------


def test_rubric_precedes_scoring_and_lands_in_the_scorepad() -> None:
    grm = AgenticGRM(sigma=10.0, base_verbosity={"p": 100})
    rubric = Rubric(["correctness", "clarity"], [0.7, 0.3])
    entry = grm.evaluate("p", rubric, Candidate("a", "short"), [1.0, 0.5])
    assert entry.total == pytest.approx(0.85)
    assert grm.scorepad and grm.scorepad[0].rubric == rubric.criteria


def test_verbosity_cap_disqualifies_padded_answers() -> None:
    """Budget-based verbosity control mitigates reward hacking toward length."""
    grm = AgenticGRM(sigma=2.0, base_verbosity={"p": 10})
    short = Candidate("short", "x" * 15)
    padded = Candidate("padded", "x" * 500)
    winner = grm.compare("p", Rubric(["quality"]), short, padded, [0.1], [1.0])
    assert winner == "short", "a much longer answer must lose despite a better score"


def test_tournament_produces_a_group_reward() -> None:
    grm = AgenticGRM(sigma=10.0, base_verbosity={"p": 100})
    rubric = Rubric(["quality"])
    cands = [Candidate(c, "x" * 10) for c in "abc"]
    scores = {"a": [0.9], "b": [0.5], "c": [0.1]}
    wins = tournament(grm, "p", rubric, cands, scores)
    assert wins["a"] > wins["b"] > wins["c"]
    assert all(0.0 <= v <= 1.0 for v in wins.values())


def test_rubric_requires_criteria() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Rubric([])


# --- MOPD -------------------------------------------------------------------


def test_opd_reward_is_the_clipped_log_ratio() -> None:
    teacher = torch.tensor([[-1.0, -2.0, -0.1]])
    student = torch.tensor([[-1.5, -2.0, -9.0]])
    r = opd_reward(teacher, student, r_max=4.0)
    assert torch.allclose(r, torch.tensor([[0.5, 0.0, 4.0]]))     # third one clipped


def test_opd_reward_is_zero_when_the_student_matches() -> None:
    lp = torch.randn(2, 5)
    assert torch.allclose(opd_reward(lp, lp), torch.zeros_like(lp))


def test_opd_reward_carries_no_gradient() -> None:
    """``sg`` in Eq. 15: it is a reward, not a differentiable loss term."""
    teacher = torch.randn(1, 4, requires_grad=True)
    student = torch.randn(1, 4, requires_grad=True)
    assert not opd_reward(teacher, student).requires_grad


def test_clipping_bounds_extreme_advantages() -> None:
    teacher = torch.tensor([[0.0]])
    student = torch.tensor([[-1000.0]])
    assert float(opd_reward(teacher, student, r_max=4.0)) == 4.0


def test_reward_routes_to_the_matching_domain_and_effort_teacher() -> None:
    student = torch.tensor([[-1.0]])
    teachers = {
        (d, e): torch.tensor([[-1.0 + 0.1 * i]])
        for i, (d, e) in enumerate(effort_experts())
    }
    a = multi_teacher_reward(teachers, student, "general", "low", cfg=MOPDConfig())
    b = multi_teacher_reward(teachers, student, "coding_agent", "max", cfg=MOPDConfig())
    assert not torch.allclose(a, b)
    with pytest.raises(KeyError):
        multi_teacher_reward(teachers, student, "nonexistent", "low")


# --- AgentENV ---------------------------------------------------------------


def test_paused_sandbox_consumes_nothing() -> None:
    """A sandbox can be paused whenever the agent waits on inference -- as much
    as 98% of its lifetime."""
    sb = LocalSandbox(0)
    sb.start()
    sb.tick(2)
    sb.pause()
    sb.tick(98)
    assert sb.paused_fraction == pytest.approx(0.98)


def test_fork_branches_without_disturbing_the_original() -> None:
    """Forking supports reward judging without side effects."""
    sb = LocalSandbox(0)
    sb.start()
    sb.memory["file"] = "original"
    child = sb.fork()
    child.memory["file"] = "modified"
    assert sb.memory["file"] == "original"
    assert sb.state is SandboxState.RUNNING


def test_incremental_checkpoints_store_only_dirty_pages() -> None:
    sb = LocalSandbox(0)
    sb.start()
    sb.memory.update({"a": 1, "b": 2})
    first = sb.snapshot()
    assert first.size() == 2

    sb.memory["b"] = 3                       # only one page dirtied
    second = sb.snapshot()
    assert second.size() == 1
    assert second.parent == first.ident
    assert sb.restore() == {"a": 1, "b": 3}


def test_lifecycle_transitions_are_enforced() -> None:
    sb = LocalSandbox(0)
    with pytest.raises(RuntimeError):
        sb.pause()                            # not running yet
    sb.start()
    sb.pause()
    with pytest.raises(RuntimeError):
        sb.pause()
    sb.resume()
    sb.destroy()
    with pytest.raises(RuntimeError):
        sb.start()


def test_pool_overcommits_because_paused_sandboxes_are_free() -> None:
    pool = SandboxPool(capacity=4)
    boxes = [pool.create() for _ in range(4)]
    with pytest.raises(RuntimeError, match="capacity"):
        pool.create()
    for sb in boxes[:3]:
        sb.pause()
    pool.create()
    assert pool.paused_count() == 3
    assert pool.overcommit_ratio() > 1.0


# --- SFT --------------------------------------------------------------------


def test_sft_supervises_only_the_assistant_turn() -> None:
    tok = ByteTokenizer(512)
    conv = Conversation(messages=[
        Message("user", "what is 2+2?"),
        Message("assistant", think="add them", content="4"),
    ])
    ex = build_sft_example(conv, tok, SFTConfig(mask_prompt=True))
    assert ex.n_supervised > 0
    assert ex.n_supervised < ex.input_ids.numel()
    assert int((ex.labels[:5] == -100).sum()) == 5


def test_sft_masks_the_json_fallback_block() -> None:
    tok = ByteTokenizer(512)
    conv = Conversation(messages=[
        Message("assistant", think="", content="",
                tool_calls=[ToolCall("t", 1, raw_json='{"a":1}')]),
    ])
    ex = build_sft_example(conv, tok, SFTConfig(mask_prompt=False))
    assert int((ex.labels == -100).sum()) > 0
