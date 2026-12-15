"""NumPy DQN with candidate-pair scoring and a separate wait head."""

import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from mapf_warehouse.assignment.baselines import AssignmentPolicy
from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    CandidateFeatures,
    WaitAction,
)

Array: TypeAlias = np.ndarray
ActionToken: TypeAlias = str


def encode_global(context: AssignmentDecisionContext) -> Array:
    """Normalize observable global features for neural-network input."""
    tick, horizon, queue, unfinished, idle, busy, age, mean_risk = (
        context.observation.global_features
    )
    robot_count = max(1, len(context.observation.robots))
    normalizer = max(1.0, np.log1p(10.0 + robot_count))
    return np.asarray(
        [
            np.clip(tick / max(1.0, horizon), 0.0, 2.0),
            np.log1p(max(0.0, queue)) / normalizer,
            np.log1p(max(0.0, unfinished)) / normalizer,
            idle / robot_count,
            busy / robot_count,
            age / (age + max(1.0, horizon)),
            mean_risk,
        ],
        dtype=np.float32,
    )


def encode_candidate(candidate: CandidateFeatures) -> Array:
    """Normalize pickup distance, summed estimated risk, and idle duration."""
    distance = max(0.0, candidate.pickup_path_distance)
    risk_sum = max(0.0, candidate.pickup_path_risk_sum)
    idle_time = max(0.0, candidate.robot_idle_time)
    return np.asarray(
        [
            distance / (distance + 20.0),
            risk_sum / (distance + 1.0),
            idle_time / (idle_time + 10.0),
        ],
        dtype=np.float32,
    )


def _action_token(action: AssignmentAction) -> ActionToken:
    if isinstance(action, WaitAction):
        return "wait"
    if isinstance(action, AssignAction):
        return f"assign:{action.robot_id}"
    raise TypeError(f"unsupported action type: {type(action).__name__}")


@dataclass(frozen=True)
class ReplayTransition:
    """Policy-only state/action transition stored in replay memory."""

    state_global: Array
    state_candidates: dict[str, Array]
    valid_actions: tuple[ActionToken, ...]
    action: ActionToken
    reward: float
    next_global: Array
    next_candidates: dict[str, Array]
    next_valid_actions: tuple[ActionToken, ...]
    done: bool


class ReplayBuffer:
    """Bounded uniform replay memory with an explicit random seed."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._items: deque[ReplayTransition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, transition: ReplayTransition) -> None:
        self._items.append(transition)

    def sample(self, batch_size: int) -> list[ReplayTransition]:
        if not 1 <= batch_size <= len(self._items):
            raise ValueError("batch_size must be between 1 and replay size")
        return self._rng.sample(list(self._items), batch_size)


class _AdamMLP:
    """Two-layer ReLU scalar regressor trained with minibatch Adam."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        rng: np.random.Generator,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.w1 = rng.normal(0.0, np.sqrt(2 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.w2 = rng.normal(0.0, np.sqrt(2 / hidden_size), (hidden_size, 1))
        self.b2 = np.zeros(1)
        self._params = [self.w1, self.b1, self.w2, self.b2]
        self._m = [np.zeros_like(param) for param in self._params]
        self._v = [np.zeros_like(param) for param in self._params]
        self._step = 0

    def predict(self, inputs: Array) -> Array:
        inputs = np.atleast_2d(inputs).astype(float, copy=False)
        hidden = np.maximum(0.0, inputs @ self.w1 + self.b1)
        return (hidden @ self.w2 + self.b2).reshape(-1)

    def train_batch(
        self,
        inputs: Array,
        targets: Array,
        learning_rate: float,
        *,
        huber_delta: float | None = None,
        gradient_clip_norm: float | None = None,
    ) -> None:
        """One Adam step on mean squared error, or Huber loss when ``huber_delta`` is set."""
        self._apply_adam(
            self.gradients(inputs, targets, huber_delta=huber_delta,
                           gradient_clip_norm=gradient_clip_norm),
            learning_rate,
        )

    def gradients(
        self,
        inputs: Array,
        targets: Array,
        *,
        huber_delta: float | None = None,
        gradient_clip_norm: float | None = None,
    ) -> list[Array]:
        """Loss gradients for ``w1, b1, w2, b2``.

        Mean squared error differentiates ``mean(e**2)``. The Huber gradient is
        ``clip(e, -delta, delta) / n``, the derivative of ``0.5 * e**2`` inside
        the threshold. ``gradient_clip_norm`` rescales the combined gradient of
        all parameters to at most that L2 norm.
        """
        inputs = np.atleast_2d(inputs).astype(float, copy=False)
        targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        pre_activation = inputs @ self.w1 + self.b1
        hidden = np.maximum(0.0, pre_activation)
        predictions = hidden @ self.w2 + self.b2
        errors = predictions - targets
        if huber_delta is None:
            grad_output = 2.0 * errors / len(inputs)
        else:
            grad_output = np.clip(errors, -huber_delta, huber_delta) / len(inputs)
        grad_w2 = hidden.T @ grad_output
        grad_b2 = grad_output.sum(axis=0)
        grad_hidden = grad_output @ self.w2.T
        grad_pre = grad_hidden * (pre_activation > 0.0)
        grad_w1 = inputs.T @ grad_pre
        grad_b1 = grad_pre.sum(axis=0)
        gradients = [grad_w1, grad_b1, grad_w2, grad_b2]
        if gradient_clip_norm is not None:
            norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in gradients)))
            if norm > gradient_clip_norm:
                gradients = [g * (gradient_clip_norm / norm) for g in gradients]
        return gradients

    def copy_from(self, other: "_AdamMLP") -> None:
        if self.input_size != other.input_size or self.hidden_size != other.hidden_size:
            raise ValueError("network dimensions must match")
        for target, source in zip(self._params, other._params, strict=True):
            target[...] = source

    def state(self) -> dict[str, Array]:
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state(self, state: dict[str, Array]) -> None:
        checked = []
        for name, parameter in zip(
            ("w1", "b1", "w2", "b2"), self._params, strict=True
        ):
            value = np.asarray(state[name], dtype=float)
            if value.shape != parameter.shape:
                raise ValueError(f"checkpoint shape mismatch for {name}")
            if not np.isfinite(value).all():
                raise ValueError(f"checkpoint values must be finite for {name}")
            checked.append(value)
        for parameter, value in zip(self._params, checked, strict=True):
            parameter[...] = value

    def _apply_adam(self, gradients: list[Array], learning_rate: float) -> None:
        self._step += 1
        beta1, beta2 = 0.9, 0.999
        for index, (parameter, gradient) in enumerate(
            zip(self._params, gradients, strict=True)
        ):
            self._m[index] = beta1 * self._m[index] + (1 - beta1) * gradient
            self._v[index] = beta2 * self._v[index] + (1 - beta2) * gradient**2
            first = self._m[index] / (1 - beta1**self._step)
            second = self._v[index] / (1 - beta2**self._step)
            parameter -= learning_rate * first / (np.sqrt(second) + 1e-8)


class DQNAgent(AssignmentPolicy):
    """Candidate-scoring DQN; set ``double_dqn`` for Double-DQN targets."""

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        learning_rate: float = 1e-3,
        discount: float = 0.99,
        replay_capacity: int = 10_000,
        batch_size: int = 32,
        target_update_frequency: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 2_000,
        seed: int | None = None,
        double_dqn: bool = False,
        shaping_potential: Callable[[AssignmentDecisionContext], float] | None = None,
        reward_scale: float = 1.0,
        huber_delta: float | None = None,
        gradient_clip_norm: float | None = None,
    ) -> None:
        """Defaults reproduce the original agent; stability options are opt-in.

        ``reward_scale`` multiplies the (optionally shaped) reward stored in
        replay. A positive constant leaves the optimal policy unchanged and
        only rescales Q-values. Returned episode rewards stay unscaled.
        """
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        if huber_delta is not None and (not np.isfinite(huber_delta) or huber_delta <= 0):
            raise ValueError("huber_delta must be finite and positive when set")
        if gradient_clip_norm is not None and (
            not np.isfinite(gradient_clip_norm) or gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be finite and positive when set")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if not 0 < learning_rate or not np.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        if batch_size <= 0 or replay_capacity < batch_size:
            raise ValueError("replay_capacity must be at least batch_size > 0")
        if target_update_frequency <= 0:
            raise ValueError("target_update_frequency must be positive")
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if epsilon_decay_steps <= 0:
            raise ValueError("epsilon_decay_steps must be positive")

        self.hidden_size = hidden_size
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_steps = epsilon_decay_steps
        self.double_dqn = double_dqn
        self.shaping_potential = shaping_potential
        self.reward_scale = float(reward_scale)
        self.huber_delta = None if huber_delta is None else float(huber_delta)
        self.gradient_clip_norm = (
            None if gradient_clip_norm is None else float(gradient_clip_norm)
        )
        # Counts exploratory (training) decisions only; it drives epsilon decay.
        self.decisions = 0
        self.updates = 0
        self.last_episode_truncated = False
        self._rng = np.random.default_rng(seed)
        self._action_rng = random.Random(seed)
        self.replay = ReplayBuffer(replay_capacity, seed)
        self.online_candidate = _AdamMLP(10, hidden_size, self._rng)
        self.online_wait = _AdamMLP(7, hidden_size, self._rng)
        self.target_candidate = _AdamMLP(10, hidden_size, self._rng)
        self.target_wait = _AdamMLP(7, hidden_size, self._rng)
        self._sync_target()

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.decisions / self.epsilon_decay_steps)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        """Select from valid actions only, with a separate wait score.

        Greedy calls (``explore=False``) leave the epsilon schedule and the
        exploration RNG untouched, so evaluating a policy mid-training does not
        change how training continues.
        """
        actions = context.valid_actions
        if not actions:
            raise ValueError("decision context must include at least one valid action")
        if explore:
            epsilon = self.epsilon
            self.decisions += 1
            if self._action_rng.random() < epsilon:
                return self._action_rng.choice(actions)
        values = self.action_values(context)
        return max(actions, key=lambda action: values[_action_token(action)])

    def action_values(
        self,
        context: AssignmentDecisionContext,
        *,
        target: bool = False,
    ) -> dict[ActionToken, float]:
        """Score valid assignments and wait from policy-visible features."""
        global_features = encode_global(context)
        candidate_network = self.target_candidate if target else self.online_candidate
        wait_network = self.target_wait if target else self.online_wait
        candidate_features = {
            row.robot_id: encode_candidate(row) for row in context.candidates
        }
        result: dict[ActionToken, float] = {}
        for action in context.valid_actions:
            if isinstance(action, WaitAction):
                result["wait"] = float(wait_network.predict(global_features)[0])
            elif isinstance(action, AssignAction):
                if action.robot_id not in candidate_features:
                    raise ValueError("valid assignment has no candidate features")
                inputs = np.concatenate(
                    [global_features, candidate_features[action.robot_id]]
                )
                result[_action_token(action)] = float(
                    candidate_network.predict(inputs)[0]
                )
        return result

    def remember(
        self,
        context: AssignmentDecisionContext,
        action: AssignmentAction,
        reward: float,
        next_context: AssignmentDecisionContext,
        *,
        done: bool,
    ) -> None:
        """Store a policy-only transition in replay memory."""
        if action not in context.valid_actions:
            raise ValueError("cannot store an invalid action")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self.replay.add(
            ReplayTransition(
                state_global=encode_global(context),
                state_candidates={
                    row.robot_id: encode_candidate(row)
                    for row in context.candidates
                },
                valid_actions=tuple(
                    _action_token(candidate) for candidate in context.valid_actions
                ),
                action=_action_token(action),
                reward=float(reward),
                next_global=encode_global(next_context),
                next_candidates={
                    row.robot_id: encode_candidate(row)
                    for row in next_context.candidates
                },
                next_valid_actions=tuple(
                    _action_token(candidate)
                    for candidate in next_context.valid_actions
                ),
                done=done,
            )
        )

    def train_batch(self) -> float | None:
        """Sample replay, apply DQN/Double-DQN targets, and update target copy."""
        if len(self.replay) < self.batch_size:
            return None
        batch = self.replay.sample(self.batch_size)
        candidate_inputs: list[Array] = []
        candidate_targets: list[float] = []
        wait_inputs: list[Array] = []
        wait_targets: list[float] = []
        errors: list[float] = []

        for transition in batch:
            if transition.action == "wait":
                current = float(self.online_wait.predict(transition.state_global)[0])
            else:
                robot_id = transition.action.removeprefix("assign:")
                current = float(
                    self.online_candidate.predict(
                        np.concatenate(
                            [
                                transition.state_global,
                                transition.state_candidates[robot_id],
                            ]
                        )
                    )[0]
                )
            target = self._bellman_target(transition)
            errors.append(target - current)
            if transition.action == "wait":
                wait_inputs.append(transition.state_global)
                wait_targets.append(target)
            else:
                robot_id = transition.action.removeprefix("assign:")
                candidate_inputs.append(
                    np.concatenate(
                        [
                            transition.state_global,
                            transition.state_candidates[robot_id],
                        ]
                    )
                )
                candidate_targets.append(target)

        loss_options = {
            "huber_delta": self.huber_delta,
            "gradient_clip_norm": self.gradient_clip_norm,
        }
        if candidate_inputs:
            self.online_candidate.train_batch(
                np.stack(candidate_inputs),
                np.asarray(candidate_targets),
                self.learning_rate,
                **loss_options,
            )
        if wait_inputs:
            self.online_wait.train_batch(
                np.stack(wait_inputs),
                np.asarray(wait_targets),
                self.learning_rate,
                **loss_options,
            )
        self.updates += 1
        if self.updates % self.target_update_frequency == 0:
            self._sync_target()
        return float(np.mean(np.abs(errors)))

    def train_episode(
        self,
        environment: "TaskAssignmentEnvironment",
        *,
        seed: int | None = None,
        max_steps: int = 300,
    ) -> float:
        """Train one episode, returning partial reward if its tick cap is reached."""
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        episode_seed = (
            seed if seed is not None else int(self._rng.integers(0, 2**32))
        )
        environment.reset(seed=episode_seed)
        context = environment.decision_context()
        total_reward = 0.0
        steps = 0
        while not environment.done and steps < max_steps:
            action = self.select_action(context, explore=True)
            transition = environment.step(action)
            next_context = environment.decision_context()
            training_reward = self._training_reward(
                transition.reward,
                context,
                next_context,
                done=transition.done,
            )
            self.remember(
                context,
                action,
                training_reward,
                next_context,
                done=transition.done,
            )
            self.train_batch()
            total_reward += transition.reward
            context = next_context
            steps += 1
        self.last_episode_truncated = not environment.done
        return total_reward

    def _training_reward(
        self,
        reward: float,
        context: AssignmentDecisionContext,
        next_context: AssignmentDecisionContext,
        *,
        done: bool,
    ) -> float:
        """Apply optional shaping, then the positive reward scale, to training only."""
        if self.shaping_potential is None:
            return self.reward_scale * reward
        current = float(self.shaping_potential(context))
        following = 0.0 if done else float(self.shaping_potential(next_context))
        if not np.isfinite(current) or not np.isfinite(following):
            raise ValueError("shaping potential must be finite")
        return self.reward_scale * (reward + self.discount * following - current)

    def save(self, path: str | Path) -> None:
        """Save online/target weights and schedule counters to a NumPy archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Array] = {
            "hidden_size": np.asarray(self.hidden_size),
            "double_dqn": np.asarray(self.double_dqn),
            "decisions": np.asarray(self.decisions),
            "updates": np.asarray(self.updates),
            "epsilon_start": np.asarray(self.epsilon_start),
            "epsilon_end": np.asarray(self.epsilon_end),
            "epsilon_decay_steps": np.asarray(self.epsilon_decay_steps),
            # Training-only settings, stored for provenance; load() ignores them.
            "train_learning_rate": np.asarray(self.learning_rate),
            "train_discount": np.asarray(self.discount),
            "train_reward_scale": np.asarray(self.reward_scale),
            "train_huber_delta": np.asarray(
                np.nan if self.huber_delta is None else self.huber_delta
            ),
            "train_gradient_clip_norm": np.asarray(
                np.nan if self.gradient_clip_norm is None else self.gradient_clip_norm
            ),
            "train_batch_size": np.asarray(self.batch_size),
            "train_target_update_frequency": np.asarray(self.target_update_frequency),
        }
        for prefix, network in (
            ("online_candidate", self.online_candidate),
            ("online_wait", self.online_wait),
            ("target_candidate", self.target_candidate),
            ("target_wait", self.target_wait),
        ):
            payload.update(
                {f"{prefix}_{name}": value for name, value in network.state().items()}
            )
        with path.open("wb") as file:
            np.savez_compressed(file, **payload)

    def load(self, path: str | Path) -> None:
        """Restore network weights/counters from a compatible checkpoint."""
        with np.load(path, allow_pickle=False) as payload:
            if int(payload["hidden_size"]) != self.hidden_size:
                raise ValueError("checkpoint hidden_size does not match agent")
            if bool(payload["double_dqn"]) != self.double_dqn:
                raise ValueError("checkpoint DQN variant does not match agent")
            self.decisions = int(payload["decisions"])
            self.updates = int(payload["updates"])
            for prefix, network in (
                ("online_candidate", self.online_candidate),
                ("online_wait", self.online_wait),
                ("target_candidate", self.target_candidate),
                ("target_wait", self.target_wait),
            ):
                network.load_state(
                    {
                        name: payload[f"{prefix}_{name}"]
                        for name in ("w1", "b1", "w2", "b2")
                    }
                )

    def _bellman_target(self, transition: ReplayTransition) -> float:
        if transition.done:
            return transition.reward
        next_values = self._transition_action_values(transition)
        if not next_values:
            raise ValueError("nonterminal replay transition has no valid next action")
        if self.double_dqn:
            chosen = max(
                next_values,
                key=lambda token: self._transition_action_value(
                    transition, token, online=True
                ),
            )
            future = self._transition_action_value(transition, chosen, online=False)
        else:
            future = max(next_values.values())
        return transition.reward + self.discount * future

    def _transition_action_values(
        self,
        transition: ReplayTransition,
    ) -> dict[ActionToken, float]:
        result: dict[ActionToken, float] = {}
        for token in transition.next_valid_actions:
            result[token] = self._transition_action_value(
                transition, token, online=False
            )
        return result

    def _transition_action_value(
        self,
        transition: ReplayTransition,
        token: ActionToken,
        *,
        online: bool,
    ) -> float:
        if token == "wait":
            network = self.online_wait if online else self.target_wait
            return float(network.predict(transition.next_global)[0])
        robot_id = token.removeprefix("assign:")
        network = self.online_candidate if online else self.target_candidate
        return float(
            network.predict(
                np.concatenate(
                    [
                        transition.next_global,
                        transition.next_candidates[robot_id],
                    ]
                )
            )[0]
        )

    def _sync_target(self) -> None:
        self.target_candidate.copy_from(self.online_candidate)
        self.target_wait.copy_from(self.online_wait)


if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment


__all__ = [
    "DQNAgent",
    "ReplayBuffer",
    "ReplayTransition",
    "encode_candidate",
    "encode_global",
]
