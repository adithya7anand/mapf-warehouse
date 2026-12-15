"""v2 DQN and Double DQN: residual greedy prior, semi-MDP targets, one dueling scorer.

Every valid action, Wait included, is scored by the same network:

    Q(s, a) = c * g(s, a) + V(s) + A(s, a) - mean_{a' valid} A(s, a')

- ``g`` is the risk-aware greedy prior (:mod:`~mapf_warehouse.assignment.prior`),
  and ``c = prior_scale * reward_scale`` puts it in the learner's reward units
  (one greedy cost unit = one task-tick, before scaling).
- ``V`` (state features) and ``A`` (state + action features) are two small
  ReLU networks: the dueling decomposition of Wang et al. (2016).
- The advantage output layer starts at exactly zero, so an untrained agent is
  the prior-only control and picks what risk-aware greedy picks.
- Targets use decision-to-decision transitions (:mod:`.semi_mdp`):
  ``y = R + gamma**tau * max_a' Q_target(s', a')``, with no bootstrap at a
  terminal end; Double DQN chooses ``a'`` with the online network
  (van Hasselt et al. 2016).
- Value warm start: the first ``value_warmup_episodes`` act with the prior
  (plus exploration) and only collect data; ``V`` is then fitted to their
  Monte-Carlo discounted returns before any Q-learning update. This is the
  evaluation step of policy iteration for the greedy policy. Without it, ``V``
  starts near 0, far above the true (negative) values, and a Wait, whose next
  decision comes one tick later, bootstraps from that optimism sooner than an
  assignment does, so Wait looks better than it is.
- ``advantage_l2`` adds ``lambda * mean(A_centred**2)`` to the loss, so the
  residual leaves the prior only where TD evidence keeps supporting it.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mapf_warehouse.assignment.features import (
    ACTION_FEATURES,
    FEATURE_VERSION,
    STATE_FEATURES,
    encode_decision,
)
from mapf_warehouse.assignment.prior import (
    action_token,
    check_prior_settings,
    prior_scores,
    select_by_preference,
)
from mapf_warehouse.assignment.semi_mdp import (
    SemiMDPTransition,
    WaitHold,
    monte_carlo_returns,
    run_semi_mdp_episode,
)
from mapf_warehouse.assignment.state import (
    AssignmentAction,
    AssignmentDecisionContext,
    WaitAction,
)

if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment

_PARAMETERS = ("w_v1", "b_v1", "w_v2", "b_v2", "w_a1", "b_a1", "w_a2", "b_a2")


class DuelingScorer:
    """Numpy dueling network: ``V(s)`` and a shared advantage scorer ``A(s, a)``.

    Inputs are batched: state features ``xs`` (B, Ds), action rows ``xa``
    (B, K, Da) and a 0/1 validity ``mask`` (B, K). Advantages are centred on the
    mean over valid actions; invalid slots are returned as 0.
    """

    def __init__(self, state_size: int, action_size: int, hidden_size: int,
                 rng: np.random.Generator) -> None:
        if min(state_size, action_size, hidden_size) <= 0:
            raise ValueError("network sizes must be positive")
        self.state_size, self.action_size, self.hidden_size = state_size, action_size, hidden_size
        joint = state_size + action_size
        self.params = {
            "w_v1": rng.normal(0.0, np.sqrt(2.0 / state_size), (state_size, hidden_size)),
            "b_v1": np.zeros(hidden_size),
            "w_v2": np.zeros(hidden_size),
            "b_v2": np.zeros(1),
            "w_a1": rng.normal(0.0, np.sqrt(2.0 / joint), (joint, hidden_size)),
            "b_a1": np.zeros(hidden_size),
            # Zero advantage head: the untrained scorer adds exactly nothing to the prior.
            "w_a2": np.zeros(hidden_size),
            "b_a2": np.zeros(1),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_steps = 0

    def _forward(self, xs: np.ndarray, xa: np.ndarray, mask: np.ndarray):
        p = self.params
        pre_v = xs @ p["w_v1"] + p["b_v1"]
        hidden_v = np.maximum(0.0, pre_v)
        value = hidden_v @ p["w_v2"] + p["b_v2"][0]
        batch, slots, _ = xa.shape
        joint = np.concatenate(
            [np.broadcast_to(xs[:, None, :], (batch, slots, xs.shape[1])), xa], axis=2
        )
        pre_a = joint @ p["w_a1"] + p["b_a1"]
        hidden_a = np.maximum(0.0, pre_a)
        raw = hidden_a @ p["w_a2"] + p["b_a2"][0]
        count = mask.sum(axis=1)
        mean = (raw * mask).sum(axis=1) / count
        centred = (raw - mean[:, None]) * mask
        return value, centred, (pre_v, hidden_v, joint, pre_a, hidden_a, count)

    def evaluate(self, xs: np.ndarray, xa: np.ndarray,
                 mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``V`` (B,) and centred advantages (B, K)."""
        value, centred, _ = self._forward(xs, xa, mask)
        return value, centred

    def gradients(self, xs, xa, mask, taken, prior_taken, targets, *,
                  huber_delta: float | None = 1.0,
                  advantage_l2: float = 0.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Loss gradients for the taken actions' Q, and the TD errors ``Q - y``.

        ``advantage_l2`` adds ``advantage_l2 * mean_b sum_k A_centred[b, k]**2``;
        because centred advantages sum to 0, its gradient on raw ``A[b, j]`` is
        ``2 * advantage_l2 * A_centred[b, j] / B``.
        """
        p = self.params
        value, centred, (pre_v, hidden_v, joint, pre_a, hidden_a, count) = self._forward(
            xs, xa, mask)
        batch = len(xs)
        rows = np.arange(batch)
        q_taken = prior_taken + value + centred[rows, taken]
        errors = q_taken - targets
        if huber_delta is None:
            d_q = 2.0 * errors / batch
        else:
            d_q = np.clip(errors, -huber_delta, huber_delta) / batch
        grads: dict[str, np.ndarray] = {}
        # Value stream.
        grads["w_v2"] = hidden_v.T @ d_q
        grads["b_v2"] = np.asarray([d_q.sum()])
        d_pre_v = np.outer(d_q, p["w_v2"]) * (pre_v > 0.0)
        grads["w_v1"] = xs.T @ d_pre_v
        grads["b_v1"] = d_pre_v.sum(axis=0)
        # Advantage stream: dQ/dA(s, k) = 1[k = taken] - mask_k / K.
        d_raw = -(mask / count[:, None]) * d_q[:, None]
        d_raw[rows, taken] += d_q
        if advantage_l2:
            d_raw += (2.0 * advantage_l2 / batch) * centred
        grads["w_a2"] = np.einsum("bkh,bk->h", hidden_a, d_raw)
        grads["b_a2"] = np.asarray([d_raw.sum()])
        d_pre_a = d_raw[:, :, None] * p["w_a2"][None, None, :] * (pre_a > 0.0)
        grads["w_a1"] = np.einsum("bki,bkh->ih", joint, d_pre_a)
        grads["b_a1"] = d_pre_a.sum(axis=(0, 1))
        return grads, errors

    def train_batch(self, xs, xa, mask, taken, prior_taken, targets, learning_rate: float, *,
                    huber_delta: float | None = 1.0, gradient_clip_norm: float | None = 10.0,
                    advantage_l2: float = 0.0) -> np.ndarray:
        """One Adam step; returns the TD errors before the step."""
        grads, errors = self.gradients(xs, xa, mask, taken, prior_taken, targets,
                                       huber_delta=huber_delta, advantage_l2=advantage_l2)
        self._adam(grads, learning_rate, gradient_clip_norm)
        return errors

    def train_values(self, xs: np.ndarray, targets: np.ndarray, learning_rate: float, *,
                     huber_delta: float | None = 1.0,
                     gradient_clip_norm: float | None = 10.0) -> np.ndarray:
        """One Adam step on the value stream only (advantages untouched)."""
        p = self.params
        pre_v = xs @ p["w_v1"] + p["b_v1"]
        hidden_v = np.maximum(0.0, pre_v)
        errors = hidden_v @ p["w_v2"] + p["b_v2"][0] - targets
        batch = len(xs)
        d_v = (2.0 * errors / batch if huber_delta is None
               else np.clip(errors, -huber_delta, huber_delta) / batch)
        d_pre_v = np.outer(d_v, p["w_v2"]) * (pre_v > 0.0)
        grads = {"w_v2": hidden_v.T @ d_v, "b_v2": np.asarray([d_v.sum()]),
                 "w_v1": xs.T @ d_pre_v, "b_v1": d_pre_v.sum(axis=0)}
        self._adam(grads, learning_rate, gradient_clip_norm)
        return errors

    def _adam(self, grads: dict[str, np.ndarray], learning_rate: float,
              gradient_clip_norm: float | None) -> None:
        if gradient_clip_norm is not None:
            norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
            if norm > gradient_clip_norm:
                grads = {k: g * (gradient_clip_norm / norm) for k, g in grads.items()}
        self.adam_steps += 1
        beta1, beta2 = 0.9, 0.999
        for name, gradient in grads.items():
            self._m[name] = beta1 * self._m[name] + (1 - beta1) * gradient
            self._v[name] = beta2 * self._v[name] + (1 - beta2) * gradient**2
            first = self._m[name] / (1 - beta1**self.adam_steps)
            second = self._v[name] / (1 - beta2**self.adam_steps)
            self.params[name] -= learning_rate * first / (np.sqrt(second) + 1e-8)

    def copy_from(self, other: "DuelingScorer") -> None:
        for name in _PARAMETERS:
            if self.params[name].shape != other.params[name].shape:
                raise ValueError("network dimensions must match")
            self.params[name][...] = other.params[name]

    def state(self) -> dict[str, np.ndarray]:
        return {name: value.copy() for name, value in self.params.items()}

    def load_state(self, state: Mapping[str, np.ndarray]) -> None:
        checked = {}
        for name in _PARAMETERS:
            value = np.asarray(state[name], dtype=float)
            if value.shape != self.params[name].shape:
                raise ValueError(f"checkpoint shape mismatch for {name}")
            if not np.isfinite(value).all():
                raise ValueError(f"checkpoint values must be finite for {name}")
            checked[name] = value
        for name, value in checked.items():
            self.params[name][...] = value


class _Replay:
    """Fixed-size uniform replay of encoded semi-MDP transitions."""

    def __init__(self, capacity: int, slots: int, state_size: int, action_size: int,
                 rng: np.random.Generator) -> None:
        self.capacity, self.size, self.cursor = capacity, 0, 0
        self.rng = rng
        self.xs = np.zeros((capacity, state_size))
        self.xa = np.zeros((capacity, slots, action_size))
        self.mask = np.zeros((capacity, slots))
        self.prior = np.zeros((capacity, slots))
        self.taken = np.zeros(capacity, dtype=int)
        self.reward = np.zeros(capacity)
        self.discount = np.zeros(capacity)
        self.terminal = np.zeros(capacity, dtype=bool)
        self.next_xs = np.zeros((capacity, state_size))
        self.next_xa = np.zeros((capacity, slots, action_size))
        self.next_mask = np.zeros((capacity, slots))
        self.next_prior = np.zeros((capacity, slots))

    def __len__(self) -> int:
        return self.size

    def add(self, current, taken: int, reward: float, discount: float, terminal: bool,
            following) -> None:
        i = self.cursor
        self.xs[i], self.xa[i], self.mask[i], self.prior[i] = current
        self.taken[i], self.reward[i], self.discount[i] = taken, reward, discount
        self.terminal[i] = terminal
        self.next_xs[i], self.next_xa[i], self.next_mask[i], self.next_prior[i] = following
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def sample(self, batch_size: int) -> np.ndarray:
        return self.rng.integers(0, self.size, size=batch_size)


class ResidualDQNAgent:
    """v2 DQN (``double_dqn=False``) or Double DQN with the residual greedy prior."""

    algorithm = "dqn_v2"

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        learning_rate: float = 5e-4,
        discount: float = 0.99,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        target_update_frequency: int = 250,
        learning_starts: int = 500,
        epsilon_start: float = 0.2,
        epsilon_end: float = 0.02,
        epsilon_decay_episodes: int = 500,
        reward_scale: float = 0.01,
        prior_scale: float = 1.0,
        risk_weight: float = 5.0,
        wait_margin: float = 1.0,
        huber_delta: float | None = 1.0,
        gradient_clip_norm: float | None = 10.0,
        advantage_l2: float = 1.0,
        value_warmup_episodes: int = 10,
        value_warmup_steps: int = 2_000,
        max_hold: int = 5,
        candidate_count: int = 3,
        double_dqn: bool = False,
        seed: int | None = None,
    ) -> None:
        check_prior_settings(risk_weight, prior_scale, wait_margin)
        if not np.isfinite(advantage_l2) or advantage_l2 < 0:
            raise ValueError("advantage_l2 must be finite and non-negative")
        if value_warmup_episodes < 0 or value_warmup_steps < 0:
            raise ValueError("value warm-up settings must be non-negative")
        if hidden_size <= 0 or batch_size <= 0 or replay_capacity < batch_size:
            raise ValueError("need hidden_size > 0 and replay_capacity >= batch_size > 0")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0.0 <= discount <= 1.0:
            raise ValueError("discount must be in [0, 1]")
        if target_update_frequency <= 0 or learning_starts < 0 or epsilon_decay_episodes <= 0:
            raise ValueError("target_update_frequency and epsilon_decay_episodes must be "
                             "positive; learning_starts non-negative")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        if candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        self.hidden_size = int(hidden_size)
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.batch_size = int(batch_size)
        self.target_update_frequency = int(target_update_frequency)
        self.learning_starts = int(learning_starts)
        self.epsilon_start, self.epsilon_end = float(epsilon_start), float(epsilon_end)
        self.epsilon_decay_episodes = int(epsilon_decay_episodes)
        self.reward_scale = float(reward_scale)
        self.prior_scale = float(prior_scale)
        self.risk_weight = float(risk_weight)
        self.wait_margin = float(wait_margin)
        self.huber_delta = None if huber_delta is None else float(huber_delta)
        self.gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
        self.candidate_count = int(candidate_count)
        self.double_dqn = bool(double_dqn)
        self.advantage_l2 = float(advantage_l2)
        self.value_warmup_episodes = int(value_warmup_episodes)
        self.value_warmup_steps = int(value_warmup_steps)
        self.hold = WaitHold(max_hold)
        self._warm_states: list[np.ndarray] = []
        self._warm_returns: list[float] = []
        self.prior_coefficient = self.prior_scale * self.reward_scale
        self.slots = self.candidate_count + 1
        self.episodes_trained = 0
        self.decisions = 0
        self.updates = 0
        self.last_episode_truncated = False
        self._rng = np.random.default_rng(seed)
        self._action_rng = np.random.default_rng(None if seed is None else seed + 1)
        sizes = (len(STATE_FEATURES), len(ACTION_FEATURES), self.hidden_size)
        self.online = DuelingScorer(*sizes, self._rng)
        self.target = DuelingScorer(*sizes, self._rng)
        self.target.copy_from(self.online)
        self.replay = _Replay(int(replay_capacity), self.slots, len(STATE_FEATURES),
                              len(ACTION_FEATURES), self._rng)

    # ----- scoring -------------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.episodes_trained / self.epsilon_decay_episodes)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def _encode(self, context: AssignmentDecisionContext):
        state, rows, tokens = encode_decision(context, risk_weight=self.risk_weight,
                                              candidate_count=self.candidate_count)
        if len(tokens) > self.slots:
            raise ValueError("more valid actions than candidate_count + 1")
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        xa = np.zeros((self.slots, len(ACTION_FEATURES)))
        xa[:len(tokens)] = rows
        mask = np.zeros(self.slots)
        mask[:len(tokens)] = 1.0
        priors = np.zeros(self.slots)
        priors[:len(tokens)] = [self.prior_coefficient * prior[t] for t in tokens]
        return (state, xa, mask, priors), tokens

    def _preferences(self, encoded, tokens) -> dict[str, float]:
        state, xa, mask, priors = encoded
        _, centred = self.online.evaluate(state[None], xa[None], mask[None])
        return {token: float(priors[i] + centred[0, i]) for i, token in enumerate(tokens)}

    def preferences(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """Prior plus centred advantage per valid action (``V`` omitted: same for all)."""
        return self._preferences(*self._encode(context))

    def action_values(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """Full ``Q(s, a)`` per valid action, in unscaled reward units."""
        (state, xa, mask, priors), tokens = self._encode(context)
        value, centred = self.online.evaluate(state[None], xa[None], mask[None])
        return {token: float(priors[i] + value[0] + centred[0, i]) / self.reward_scale
                for i, token in enumerate(tokens)}

    def select_action(self, context: AssignmentDecisionContext, *,
                      explore: bool = False) -> AssignmentAction:
        """Greedy on the preferences; ``explore`` adds epsilon-uniform exploration.

        A chosen Wait is held until the next event (see :class:`WaitHold`).
        """
        if self.hold.active(context):
            return WaitAction()
        action, _ = self._choose(context, explore=explore)
        self.hold.update(context, action)
        return action

    def decided_by_learning(self, context: AssignmentDecisionContext) -> bool:
        """Whether the learned scores (hold aside) differ from the prior-only choice."""
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        control = select_by_preference(context, prior)
        return select_by_preference(context, self.preferences(context)) != control

    def _choose(self, context: AssignmentDecisionContext, *, explore: bool):
        encoded, tokens = self._encode(context)
        actions = context.valid_actions
        tick = context.observation.tick
        if explore:
            self.decisions += 1
            if self._action_rng.random() < self.epsilon:
                index = int(self._action_rng.integers(len(actions)))
                return actions[index], (encoded, index, tick)
        action = select_by_preference(context, self._preferences(encoded, tokens))
        return action, (encoded, tokens.index(action_token(action)), tick)

    # ----- learning ------------------------------------------------------------------------

    def train_episode(self, environment: "TaskAssignmentEnvironment", *, seed: int | None = None,
                      max_steps: int = 300) -> float:
        """One semi-MDP training episode; returns the unscaled episode reward."""
        if seed is None:
            seed = int(self._rng.integers(0, 2**32))
        warming = self.episodes_trained < self.value_warmup_episodes
        episode: list[SemiMDPTransition] = []

        def store(transition: SemiMDPTransition) -> None:
            episode.append(transition)
            self._store(transition, learn=not warming)

        total, truncated = run_semi_mdp_episode(
            environment, choose=lambda context: self._choose(context, explore=True),
            store=store, discount=self.discount, reward_scale=self.reward_scale,
            seed=seed, max_steps=max_steps, hold=self.hold,
        )
        if warming:
            for transition, value in monte_carlo_returns(episode, self.discount):
                self._warm_states.append(transition.payload[0][0])
                self._warm_returns.append(value)
            if self.episodes_trained + 1 == self.value_warmup_episodes:
                self._fit_values()
        self.last_episode_truncated = truncated
        self.episodes_trained += 1
        return total

    def _fit_values(self) -> None:
        """Fit V to the warm-up Monte-Carlo returns, then copy to the target network."""
        if self._warm_states and self.value_warmup_steps:
            states = np.stack(self._warm_states)
            returns = np.asarray(self._warm_returns)
            for _ in range(self.value_warmup_steps):
                index = self._rng.integers(0, len(states), size=min(self.batch_size, len(states)))
                self.online.train_values(states[index], returns[index], self.learning_rate,
                                         huber_delta=self.huber_delta,
                                         gradient_clip_norm=self.gradient_clip_norm)
            self.target.copy_from(self.online)
        self._warm_states, self._warm_returns = [], []

    def _store(self, transition: SemiMDPTransition, *, learn: bool = True) -> None:
        current, taken, _tick = transition.payload
        if transition.terminal:
            following = (np.zeros_like(current[0]), np.zeros_like(current[1]),
                         np.eye(1, self.slots, 0).reshape(-1), np.zeros(self.slots))
        else:
            following, _ = self._encode(transition.next_context)
        self.replay.add(current, taken, transition.reward, transition.discount,
                        transition.terminal, following)
        if learn and len(self.replay) >= max(self.batch_size, self.learning_starts):
            self.train_batch()

    def bootstrap_targets(self, index: np.ndarray) -> np.ndarray:
        """``y = R + gamma**tau * Q_target(s', a*)`` (0 future at a terminal end)."""
        r = self.replay
        mask = r.next_mask[index]
        value_t, centred_t = self.target.evaluate(r.next_xs[index], r.next_xa[index], mask)
        q_target = r.next_prior[index] + value_t[:, None] + centred_t
        invalid = mask == 0.0
        if self.double_dqn:
            _, centred_o = self.online.evaluate(r.next_xs[index], r.next_xa[index], mask)
            ranking = np.where(invalid, -np.inf, r.next_prior[index] + centred_o)
            future = q_target[np.arange(len(index)), np.argmax(ranking, axis=1)]
        else:
            future = np.where(invalid, -np.inf, q_target).max(axis=1)
        future = np.where(r.terminal[index], 0.0, future)
        return r.reward[index] + r.discount[index] * future

    def train_batch(self) -> float | None:
        """One minibatch update of the online scorer; syncs the target network."""
        if len(self.replay) < self.batch_size:
            return None
        index = self.replay.sample(self.batch_size)
        r = self.replay
        targets = self.bootstrap_targets(index)
        prior_taken = r.prior[index, r.taken[index]]
        errors = self.online.train_batch(
            r.xs[index], r.xa[index], r.mask[index], r.taken[index], prior_taken, targets,
            self.learning_rate, huber_delta=self.huber_delta,
            gradient_clip_norm=self.gradient_clip_norm, advantage_l2=self.advantage_l2,
        )
        self.updates += 1
        if self.updates % self.target_update_frequency == 0:
            self.target.copy_from(self.online)
        return float(np.mean(np.abs(errors)))

    # ----- checkpoints ---------------------------------------------------------------------

    def hyperparameters(self) -> dict[str, object]:
        return {
            "hidden_size": self.hidden_size, "learning_rate": self.learning_rate,
            "discount": self.discount, "batch_size": self.batch_size,
            "target_update_frequency": self.target_update_frequency,
            "learning_starts": self.learning_starts, "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end, "epsilon_decay_episodes": self.epsilon_decay_episodes,
            "reward_scale": self.reward_scale, "prior_scale": self.prior_scale,
            "risk_weight": self.risk_weight, "wait_margin": self.wait_margin,
            "huber_delta": self.huber_delta, "gradient_clip_norm": self.gradient_clip_norm,
            "advantage_l2": self.advantage_l2, "value_warmup_episodes": self.value_warmup_episodes,
            "value_warmup_steps": self.value_warmup_steps, "max_hold": self.hold.max_hold,
            "candidate_count": self.candidate_count, "double_dqn": self.double_dqn,
        }

    def save(self, path: str | Path) -> None:
        """Weights, counters and the scoring settings (needed to rebuild the policy)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "format": np.asarray("dqn-v2"),
            "feature_version": np.asarray(FEATURE_VERSION),
            "settings_json": np.asarray(json.dumps(self.hyperparameters(), sort_keys=True)),
            "episodes_trained": np.asarray(self.episodes_trained),
            "decisions": np.asarray(self.decisions),
            "updates": np.asarray(self.updates),
        }
        for prefix, network in (("online", self.online), ("target", self.target)):
            payload.update({f"{prefix}_{k}": v for k, v in network.state().items()})
        with path.open("wb") as stream:
            np.savez_compressed(stream, **payload)

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["format"]) != "dqn-v2":
                raise ValueError("not a v2 DQN checkpoint")
            if str(payload["feature_version"]) != FEATURE_VERSION:
                raise ValueError("checkpoint was trained on a different feature version")
            settings = json.loads(str(payload["settings_json"]))
            for key in ("hidden_size", "reward_scale", "prior_scale", "risk_weight",
                        "wait_margin", "max_hold", "candidate_count", "double_dqn"):
                if settings[key] != self.hyperparameters()[key]:
                    raise ValueError(f"checkpoint {key} does not match this agent")
            self.episodes_trained = int(payload["episodes_trained"])
            self.decisions = int(payload["decisions"])
            self.updates = int(payload["updates"])
            for prefix, network in (("online", self.online), ("target", self.target)):
                network.load_state({k: payload[f"{prefix}_{k}"] for k in _PARAMETERS})

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, seed: int | None = None) -> "ResidualDQNAgent":
        """Rebuild an agent with the checkpoint's own settings, then load its weights."""
        with np.load(path, allow_pickle=False) as payload:
            settings = json.loads(str(payload["settings_json"]))
        agent = cls(seed=seed, **settings)
        agent.load(path)
        return agent


__all__ = ["DuelingScorer", "ResidualDQNAgent"]
