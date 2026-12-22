"""Pilotbox agent loop: observe -> ground -> policy -> act -> record.

The planner is deliberately pluggable. ``ScriptedPlanner`` executes a list of
natural-language instructions (what a model would emit, one step at a time);
the loop itself -- grounding, ambiguity handling, policy gating, stale
element recovery, loop detection, step budget, trajectory recording -- is
the product. In production the planner would be an LLM and the environment
a real browser adapter; both are labelled substitutions, not hidden claims.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .environment import Observation, SimulatedEnvironment
from .grounding import GroundingResult, ground, parse_instruction
from .policy import Action, Decision, Policy

ConfirmCallback = Callable[[Action, str], bool]


@dataclass
class TrajectoryStep:
    index: int
    instruction: str
    url_before: str
    observation_version: int
    observation_fingerprint: str
    action: dict | None
    grounded_element_id: str | None
    grounded_label: str | None
    grounding_score: float | None
    policy_decision: str
    policy_reason: str
    result_ok: bool
    result_message: str
    recovered: bool = False  # stale element was re-grounded
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Trajectory:
    goal: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    status: str = "running"  # completed | failed | blocked | budget_exhausted
    failure_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "steps": [s.to_dict() for s in self.steps],
        }

    def summary_lines(self) -> list[str]:
        lines = [f"goal: {self.goal}", f"status: {self.status} ({len(self.steps)} steps)"]
        for s in self.steps:
            mark = "ok " if s.result_ok else "FAIL"
            lines.append(
                f"  [{s.index}] {mark} {s.instruction!r} -> "
                f"{s.grounded_label or '-'} policy={s.policy_decision} :: {s.result_message}"
            )
        if self.failure_reason:
            lines.append(f"failure: {self.failure_reason}")
        return lines


class Planner(Protocol):
    def next_instruction(self, observation: Observation, history: list[TrajectoryStep]) -> str | None:
        """Return the next instruction, or None when the goal is complete."""
        ...


class ScriptedPlanner:
    """Executes a fixed instruction list. Stands in for an LLM planner in
    tests/demos; labelled as such wherever it is used."""

    def __init__(self, instructions: list[str]) -> None:
        self._instructions = list(instructions)
        self._index = 0

    def next_instruction(self, observation: Observation, history: list[TrajectoryStep]) -> str | None:
        if self._index >= len(self._instructions):
            return None
        instruction = self._instructions[self._index]
        self._index += 1
        return instruction


class PilotboxAgent:
    def __init__(
        self,
        environment: SimulatedEnvironment,
        policy: Policy | None = None,
        confirm: ConfirmCallback | None = None,
        max_recovery_attempts: int = 2,
        loop_detection_window: int = 3,
    ) -> None:
        self.env = environment
        self.policy = policy or Policy()
        # Default: refuse destructive actions rather than auto-confirm.
        self.confirm = confirm or (lambda action, reason: False)
        self.max_recovery_attempts = max_recovery_attempts
        self.loop_detection_window = loop_detection_window
        # Cache of last grounded element per instruction, to exercise (and
        # recover from) stale references after page re-renders.
        self._element_cache: dict[str, str] = {}

    # -- action construction -------------------------------------------------
    def _action_for(self, instruction: str, grounding: GroundingResult) -> Action | None:
        parsed = parse_instruction(instruction)
        lowered = instruction.lower()
        if lowered.startswith(("scroll",)):
            dy = -600 if "up" in lowered else 600
            return Action("scroll", dy=dy, reason=instruction).validate()
        if parsed.verb in ("type", "enter", "fill", "write", "search") and grounding.best:
            return Action(
                "type", element_id=grounding.best.element.element_id,
                text=parsed.quoted_text or "", reason=instruction,
            ).validate()
        if grounding.best:
            return Action(
                "click", element_id=grounding.best.element.element_id, reason=instruction,
            ).validate()
        return None

    def _execute(self, action: Action):
        if action.type == "click":
            return self.env.click(action.element_id or "")
        if action.type == "type":
            return self.env.type_text(action.element_id or "", action.text or "")
        if action.type == "scroll":
            return self.env.scroll(action.dy or 0)
        if action.type == "navigate":
            return self.env.navigate(action.url or "")
        raise ValueError(f"cannot execute action type {action.type!r}")

    # -- main loop -------------------------------------------------------------
    def run(self, goal: str, planner: Planner) -> Trajectory:
        trajectory = Trajectory(goal=goal)
        step_index = 0
        while True:
            if step_index >= self.policy.max_steps:
                trajectory.status = "budget_exhausted"
                trajectory.failure_reason = f"step budget {self.policy.max_steps} exhausted"
                break
            observation = self.env.observe()
            instruction = planner.next_instruction(observation, trajectory.steps)
            if instruction is None:
                trajectory.status = "completed"
                break
            step = self._run_step(step_index, instruction, observation, trajectory)
            trajectory.steps.append(step)
            step_index += 1
            if step.policy_decision == Decision.DENY.value:
                trajectory.status = "blocked"
                trajectory.failure_reason = step.policy_reason
                break
            if not step.result_ok:
                trajectory.status = "failed"
                trajectory.failure_reason = step.result_message
                break
            if self._is_looping(trajectory.steps):
                trajectory.status = "failed"
                trajectory.failure_reason = (
                    f"loop detected: same action+page repeated "
                    f"{self.loop_detection_window} times"
                )
                break
        return trajectory

    def _is_looping(self, steps: list[TrajectoryStep]) -> bool:
        window = self.loop_detection_window
        if len(steps) < window:
            return False
        recent = steps[-window:]
        keys = {
            (s.action.get("type") if s.action else None, s.grounded_element_id, s.url_before)
            for s in recent
        }
        return len(keys) == 1 and recent[0].grounded_element_id is not None

    def _run_step(
        self, index: int, instruction: str, observation: Observation, trajectory: Trajectory
    ) -> TrajectoryStep:
        grounding = ground(instruction, observation)
        base = dict(
            index=index, instruction=instruction, url_before=observation.url,
            observation_version=observation.version,
            observation_fingerprint=observation.fingerprint(),
        )
        # Scroll instructions do not need an element.
        is_scroll = instruction.lower().startswith("scroll")
        if not is_scroll:
            if grounding.best is None or not grounding.confident():
                reason = (
                    "ambiguous grounding: top candidates too close "
                    f"({[(c.element.label, c.score) for c in grounding.candidates[:2]]})"
                    if grounding.ambiguous
                    else f"no confident element match for {instruction!r}"
                )
                return TrajectoryStep(
                    **base, action=None, grounded_element_id=None, grounded_label=None,
                    grounding_score=grounding.best.score if grounding.best else None,
                    policy_decision="not_evaluated", policy_reason=reason,
                    result_ok=False, result_message=reason,
                )

        action = self._action_for(instruction, grounding)
        if action is None:  # pragma: no cover - guarded above
            return TrajectoryStep(
                **base, action=None, grounded_element_id=None, grounded_label=None,
                grounding_score=None, policy_decision="not_evaluated",
                policy_reason="no action constructed", result_ok=False,
                result_message="no action constructed",
            )

        element = observation.find(action.element_id) if action.element_id else None
        verdict = self.policy.check(
            action, current_domain=self.env.domain, element=element, step=index
        )
        if verdict.decision is Decision.DENY:
            return TrajectoryStep(
                **base, action=action.to_dict(), grounded_element_id=action.element_id,
                grounded_label=element.label if element else None,
                grounding_score=grounding.best.score if grounding.best else None,
                policy_decision=verdict.decision.value, policy_reason=verdict.reason,
                result_ok=False, result_message=f"blocked by policy: {verdict.reason}",
            )
        if verdict.decision is Decision.CONFIRM and not self.confirm(action, verdict.reason):
            return TrajectoryStep(
                **base, action=action.to_dict(), grounded_element_id=action.element_id,
                grounded_label=element.label if element else None,
                grounding_score=grounding.best.score if grounding.best else None,
                policy_decision=Decision.DENY.value,
                policy_reason=f"confirmation refused: {verdict.reason}",
                result_ok=False, result_message="destructive action not confirmed; halted",
            )

        result = self._execute(action)
        recovered = False
        attempts = 0
        # Failure recovery: a stale element id (page re-rendered since the
        # observation) triggers re-observation and re-grounding by label.
        while not result.ok and result.stale and attempts < self.max_recovery_attempts:
            attempts += 1
            fresh = self.env.observe()
            regrounding = ground(instruction, fresh)
            if not regrounding.confident():
                break
            retry_action = self._action_for(instruction, regrounding)
            if retry_action is None:
                break
            retry_element = fresh.find(retry_action.element_id) if retry_action.element_id else None
            retry_verdict = self.policy.check(
                retry_action, current_domain=self.env.domain, element=retry_element, step=index
            )
            if retry_verdict.decision is Decision.DENY:
                result_message = f"recovery blocked by policy: {retry_verdict.reason}"
                return TrajectoryStep(
                    **base, action=retry_action.to_dict(),
                    grounded_element_id=retry_action.element_id,
                    grounded_label=retry_element.label if retry_element else None,
                    grounding_score=regrounding.best.score if regrounding.best else None,
                    policy_decision=retry_verdict.decision.value,
                    policy_reason=retry_verdict.reason, result_ok=False,
                    result_message=result_message, recovered=True,
                )
            action, element, grounding = retry_action, retry_element, regrounding
            result = self._execute(action)
            recovered = True

        if action.element_id:
            self._element_cache[instruction] = action.element_id
        return TrajectoryStep(
            **base, action=action.to_dict(), grounded_element_id=action.element_id,
            grounded_label=element.label if element else None,
            grounding_score=grounding.best.score if grounding.best else None,
            policy_decision=verdict.decision.value, policy_reason=verdict.reason,
            result_ok=result.ok, result_message=result.message, recovered=recovered,
        )

    def act_on_cached_element(self, instruction: str) -> TrajectoryStep:
        """Execute using a previously cached element id without re-grounding.

        Exists to demonstrate/test stale-element recovery honestly: after a
        re-render the cached id is dead, execution fails stale, and the
        agent must re-ground. Production agents hit exactly this.
        """
        observation = self.env.observe()
        cached_id = self._element_cache.get(instruction)
        if cached_id is None:
            raise KeyError(f"no cached element for {instruction!r}")
        action = Action("click", element_id=cached_id, reason=instruction).validate()
        element = observation.find(cached_id)
        verdict = self.policy.check(action, current_domain=self.env.domain, element=element, step=0)
        if verdict.decision is Decision.DENY:
            return TrajectoryStep(
                index=-1, instruction=instruction, url_before=observation.url,
                observation_version=observation.version,
                observation_fingerprint=observation.fingerprint(),
                action=action.to_dict(), grounded_element_id=cached_id,
                grounded_label=element.label if element else None, grounding_score=None,
                policy_decision=verdict.decision.value, policy_reason=verdict.reason,
                result_ok=False, result_message=f"blocked by policy: {verdict.reason}",
            )
        result = self._execute(action)
        recovered = False
        label = element.label if element else None
        if not result.ok and result.stale:
            fresh = self.env.observe()
            regrounding = ground(instruction, fresh)
            if regrounding.confident():
                retry = self._action_for(instruction, regrounding)
                if retry is not None:
                    result = self._execute(retry)
                    recovered = result.ok
                    action = retry
                    label = regrounding.best.element.label if regrounding.best else label
        return TrajectoryStep(
            index=-1, instruction=instruction, url_before=observation.url,
            observation_version=observation.version,
            observation_fingerprint=observation.fingerprint(),
            action=action.to_dict(), grounded_element_id=action.element_id,
            grounded_label=label, grounding_score=None,
            policy_decision=verdict.decision.value, policy_reason=verdict.reason,
            result_ok=result.ok, result_message=result.message, recovered=recovered,
        )


def replay(trajectory: Trajectory, environment: SimulatedEnvironment) -> dict:
    """Replay recorded actions against a fresh environment and diff outcomes.

    Deterministic replay is how agent regressions are caught: same actions,
    same fixture, any divergence in per-step success or final URL is a bug
    in the environment/agent, not model variance.
    """
    agent = PilotboxAgent(environment, policy=Policy(max_steps=max(50, len(trajectory.steps) + 1)),
                          confirm=lambda a, r: True)
    divergences: list[dict] = []
    for step in trajectory.steps:
        if not step.action:
            continue
        action = Action.from_dict(step.action)
        # Sensitive-typing blocks were policy decisions, not executions;
        # replay only steps that originally executed successfully.
        if not step.result_ok:
            continue
        result = agent._execute(action)
        if result.ok != step.result_ok:
            divergences.append({
                "step": step.index, "instruction": step.instruction,
                "expected_ok": step.result_ok, "replay_ok": result.ok,
                "message": result.message,
            })
    return {
        "steps_replayed": sum(1 for s in trajectory.steps if s.action and s.result_ok),
        "divergences": divergences,
        "final_url": environment.current_url,
        "deterministic": not divergences,
    }
