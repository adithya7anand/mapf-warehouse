"""Small-map tabular Q-learning baseline for task assignment."""

import random
from math import floor, isfinite

from mapf_warehouse.assignment.baselines import AssignmentPolicy
from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment
from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    CandidateFeatures,
    WaitAction,
)

_StateKey = tuple[int, ...]
_ActionKey = tuple[object, ...]
_TableKey = tuple[_StateKey, _ActionKey]


class TabularQLearning(AssignmentPolicy):
    """Discretized state/action Q-table with masked epsilon-greedy control."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        discount: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        if not 0 <= epsilon_min <= epsilon <= 1:
            raise ValueError("epsilon values must satisfy 0 <= min <= epsilon <= 1")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1]")
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self._rng = random.Random(seed)
        self.q_values: dict[_TableKey, float] = {}
        self.steps = 0
        self.last_episode_truncated = False

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        """Select only from environment-provided valid actions."""
        actions = context.valid_actions
        if not actions:
            raise ValueError("decision context must include at least one valid action")
        if explore and self._rng.random() < self.epsilon:
            return self._rng.choice(actions)

        best_action = actions[0]
        best_value = self._value(context, best_action)
        for action in actions[1:]:
            value = self._value(context, action)
            if value > best_value:
                best_action = action
                best_value = value
        return best_action

    def update(
        self,
        context: AssignmentDecisionContext,
        action: AssignmentAction,
        reward: float,
        next_context: AssignmentDecisionContext,
        *,
        done: bool,
    ) -> float:
        """Apply one masked Q-learning update and return the TD error."""
        if action not in context.valid_actions:
            raise ValueError("cannot learn from an invalid action")
        if not isfinite(reward):
            raise ValueError("reward must be finite")
        key = (self._state_key(context), self._action_key(context, action))
        current = self.q_values.get(key, 0.0)
        future = (
            max(self._value(next_context, candidate)
                for candidate in next_context.valid_actions)
            if not done
            else 0.0
        )
        target = reward + self.discount * future
        td_error = target - current
        self.q_values[key] = current + self.learning_rate * td_error
        self.steps += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return td_error

    def train_episode(
        self,
        environment: TaskAssignmentEnvironment,
        *,
        seed: int | None = None,
        max_steps: int = 300,
    ) -> float:
        """Train one episode, returning partial reward if its tick cap is reached."""
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        episode_seed = (
            seed if seed is not None else self._rng.randrange(0, 2**32)
        )
        environment.reset(seed=episode_seed)
        # Build action/features from the reset environment without exposing
        # simulator hidden state.
        decision = environment.decision_context()
        total_reward = 0.0
        steps = 0
        while not environment.done and steps < max_steps:
            action = self.select_action(decision, explore=True)
            transition = environment.step(action)
            next_decision = environment.decision_context()
            self.update(
                decision,
                action,
                transition.reward,
                next_decision,
                done=transition.done,
            )
            total_reward += transition.reward
            decision = next_decision
            steps += 1
        self.last_episode_truncated = not environment.done
        return total_reward

    def checkpoint_payload(self) -> dict[str, object]:
        """Return the JSON checkpoint read by the experiment harness.

        Rows hold ``state`` and ``action`` lists and a numeric ``value``; rows
        are sorted so identical tables serialize identically.
        """
        rows = [
            {"state": list(state), "action": list(action), "value": float(value)}
            for (state, action), value in self.q_values.items()
        ]
        rows.sort(key=lambda row: (repr(row["state"]), repr(row["action"])))
        return {
            "format": "tabular-q-v1",
            "learning_rate": self.learning_rate,
            "discount": self.discount,
            "steps": self.steps,
            "q_values": rows,
        }

    def load_checkpoint_payload(self, payload: dict[str, object]) -> None:
        """Replace the Q-table with rows from :meth:`checkpoint_payload`."""
        table: dict[_TableKey, float] = {}
        for row in payload["q_values"]:  # type: ignore[union-attr]
            value = float(row["value"])
            if not isfinite(value):
                raise ValueError("tabular checkpoint values must be finite")
            table[(tuple(row["state"]), tuple(row["action"]))] = value
        self.q_values = table

    def _value(
        self,
        context: AssignmentDecisionContext,
        action: AssignmentAction,
    ) -> float:
        return self.q_values.get(
            (self._state_key(context), self._action_key(context, action)), 0.0
        )

    @staticmethod
    def _state_key(context: AssignmentDecisionContext) -> _StateKey:
        features = context.observation.global_features
        tick, horizon, queue, unfinished, idle, busy, age, mean_risk = features
        phase = min(10, int(10 * tick / max(1.0, horizon)))
        return (
            min(10, int(queue)),
            min(10, int(unfinished)),
            int(idle),
            int(busy),
            phase,
            min(10, max(0, int(age))),
            min(10, max(0, int(mean_risk * 10))),
        )

    @classmethod
    def _action_key(
        cls,
        context: AssignmentDecisionContext,
        action: AssignmentAction,
    ) -> _ActionKey:
        if isinstance(action, WaitAction):
            return ("wait",)
        if not isinstance(action, AssignAction):
            raise TypeError(f"unsupported action type: {type(action).__name__}")
        candidate = next(
            (
                row
                for row in context.candidates
                if row.robot_id == action.robot_id
            ),
            None,
        )
        if candidate is None:
            raise ValueError("assignment action has no matching candidate features")
        return cls._candidate_key(candidate)

    @staticmethod
    def _candidate_key(candidate: CandidateFeatures) -> _ActionKey:
        return (
            "assign",
            candidate.robot_id,
            max(0, floor(candidate.pickup_path_distance)),
            min(20, max(0, floor(candidate.pickup_path_risk_sum * 4))),
            min(20, max(0, floor(candidate.robot_idle_time))),
        )
