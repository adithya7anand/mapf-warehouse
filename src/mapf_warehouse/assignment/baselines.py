"""Greedy assignment policies sharing the learner's decision context."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Protocol

from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    CandidateFeatures,
    WaitAction,
)

if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment


class AssignmentPolicy(Protocol):
    """Policy interface used by baselines and learning agents."""

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        """Choose from the action set already masked as valid by the env."""


@dataclass(frozen=True)
class PolicyEpisodeResult:
    """Observable aggregate metrics from one policy evaluation episode."""

    total_reward: float
    steps: int
    tasks_assigned: int
    tasks_completed: int
    tasks_remaining: int
    truncated: bool
    total_sojourn_time: float = 0.0
    planning_failures: int = 0

    @property
    def throughput_per_tick(self) -> float:
        """Completed tasks per simulated tick in this evaluation episode."""
        return self.tasks_completed / self.steps if self.steps else 0.0

    @property
    def mean_service_time(self) -> float | None:
        """Mean arrival-to-completion time, or ``None`` if no task completed."""
        if not self.tasks_completed:
            return None
        return self.total_sojourn_time / self.tasks_completed


def evaluate_policy_episode(
    policy: AssignmentPolicy,
    environment: "TaskAssignmentEnvironment",
    *,
    seed: int,
    max_steps: int = 10_000,
) -> PolicyEpisodeResult:
    """Evaluate a policy on a seeded episode without exposing hidden state.

    ``max_steps`` caps execution for policies that may refuse to assign tasks
    (e.g. an undertrained DQN that always selects wait).  When the cap is
    reached, the episode is treated as complete with the accumulated metrics.
    """
    environment.reset(seed=seed)
    total_reward = 0.0
    steps = 0
    assigned = 0
    completed = 0
    total_sojourn_time = 0.0
    planning_failures = 0
    while not environment.done and steps < max_steps:
        context = environment.decision_context()
        action = policy.select_action(context, explore=False)
        transition = environment.step(action)
        total_reward += transition.reward
        steps += 1
        assigned += transition.info["assigned_task_id"] is not None
        completed += len(transition.info["completed_task_ids"])
        total_sojourn_time += float(transition.info["sojourn_time"])
        planning_failures += int(transition.info["planning_failed"])
    final_observation = environment.observation()
    remaining = len(final_observation.pending_tasks) + sum(
        not robot.idle for robot in final_observation.robots
    )
    return PolicyEpisodeResult(
        total_reward,
        steps,
        assigned,
        completed,
        remaining,
        not environment.done,
        total_sojourn_time,
        planning_failures,
    )


class NearestRobotGreedy:
    """Assign the oldest task to its nearest available robot."""

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        del explore
        if not context.candidates:
            return WaitAction()
        nearest = min(
            context.candidates,
            key=lambda candidate: (
                candidate.pickup_path_distance,
                candidate.robot_id,
            ),
        )
        return self._candidate_action(context, nearest)

    @staticmethod
    def _candidate_action(
        context: AssignmentDecisionContext,
        candidate: CandidateFeatures,
    ) -> AssignmentAction:
        action = AssignAction(candidate.robot_id)
        return action if action in context.valid_actions else WaitAction()


class RiskAwareGreedy(NearestRobotGreedy):
    """Choose the lowest distance-plus-estimated-risk candidate."""

    def __init__(self, risk_weight: float = 5.0) -> None:
        if not isfinite(risk_weight) or risk_weight < 0:
            raise ValueError("risk_weight must be finite and non-negative")
        self.risk_weight = float(risk_weight)

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        del explore
        if not context.candidates:
            return WaitAction()
        safest = min(
            context.candidates,
            key=lambda candidate: (
                candidate.pickup_path_distance
                + self.risk_weight * candidate.pickup_path_risk_sum,
                candidate.pickup_path_distance,
                candidate.robot_id,
            ),
        )
        return self._candidate_action(context, safest)


__all__ = [
    "AssignmentPolicy",
    "NearestRobotGreedy",
    "PolicyEpisodeResult",
    "RiskAwareGreedy",
    "evaluate_policy_episode",
]
