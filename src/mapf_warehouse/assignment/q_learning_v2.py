"""v2 tabular Q-learning: compact keys, no robot ID, greedy prior for unseen entries.

``Q(s, a) = c * g(s, a) + D(s, a)``, with the risk-aware greedy prior ``g`` and
``c = prior_scale * reward_scale`` (see :mod:`~mapf_warehouse.assignment.prior`).
The table learns the residual ``D`` on compact keys:

- state key: (queue bin, idle-robot bin);
- assignment key: (rank, extra-distance bin, path-risk bin, busy-ETA bin), with
  no robot ID, so experience transfers between robots;
- Wait key: (busy-ETA bin), comparing the best busy robot with the nearest idle one.

An entry nobody has tried reads ``D = V(s)``, the state's average residual over
the actions actually taken (mostly the greedy one). Unseen actions are thus
ranked by the prior instead of beating every learned value, which is what made
v1 pick untried actions (an unvisited v1 entry read 0, above every negative
learned value). Updates use semi-MDP decision-to-decision transitions
(:mod:`.semi_mdp`). The first ``value_warmup_episodes`` act with the prior
(plus exploration) and only collect data; their Monte-Carlo returns then set
``V`` and the visited residuals (every-visit averages) before Q-learning
starts, for the same reason as in :mod:`.dqn_v2`.
"""

import random
from collections import defaultdict
from math import isfinite
from typing import TYPE_CHECKING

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
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    DecisionExtras,
    WaitAction,
)

if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment

StateKey = tuple[int, int]
ActionKey = tuple[object, ...]


def _queue_bin(queue: int) -> int:
    return 0 if queue <= 0 else 1 if queue == 1 else 2 if queue == 2 else 3 if queue <= 4 else 4


def _eta_bin(distance: float, extras: DecisionExtras | None) -> int:
    """0: no busy robot, or the best one arrives 2+ ticks later; 1: within 2 ticks; 2: 2+ sooner."""
    if extras is None or not extras.busy_robots:
        return 0
    eta = min(robot.pickup_eta for robot in extras.busy_robots)
    if eta >= distance + 2:
        return 0
    return 2 if eta <= distance - 2 else 1


def _distance_bin(distance: float, nearest: float) -> int:
    extra = (distance - nearest) / (nearest + 1.0)
    return 0 if extra <= 0 else 1 if extra <= 0.5 else 2 if extra <= 1.0 else 3


def _risk_bin(risk_sum: float, distance: float) -> int:
    mean = risk_sum / (distance + 1.0)
    return 0 if mean < 0.15 else 1 if mean < 0.3 else 2 if mean < 0.5 else 3


class ResidualTabularQ:
    """Tabular v2 learner; see the module docstring."""

    algorithm = "tabular_v2"

    def __init__(
        self,
        *,
        learning_rate: float = 0.05,
        discount: float = 0.99,
        epsilon_start: float = 0.2,
        epsilon_end: float = 0.02,
        epsilon_decay_episodes: int = 500,
        reward_scale: float = 0.01,
        prior_scale: float = 1.0,
        risk_weight: float = 5.0,
        wait_margin: float = 1.0,
        min_visits: int = 5,
        value_warmup_episodes: int = 10,
        max_hold: int = 5,
        seed: int | None = None,
    ) -> None:
        check_prior_settings(risk_weight, prior_scale, wait_margin)
        if value_warmup_episodes < 0:
            raise ValueError("value_warmup_episodes must be non-negative")
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        if not 0 <= epsilon_end <= epsilon_start <= 1 or epsilon_decay_episodes <= 0:
            raise ValueError("need 0 <= epsilon_end <= epsilon_start <= 1 and positive decay")
        if not isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        if min_visits < 1:
            raise ValueError("min_visits must be at least 1")
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.epsilon_start, self.epsilon_end = float(epsilon_start), float(epsilon_end)
        self.epsilon_decay_episodes = int(epsilon_decay_episodes)
        self.reward_scale = float(reward_scale)
        self.prior_scale = float(prior_scale)
        self.risk_weight = float(risk_weight)
        self.wait_margin = float(wait_margin)
        self.min_visits = int(min_visits)
        self.value_warmup_episodes = int(value_warmup_episodes)
        self.hold = WaitHold(max_hold)
        self._warm: list[tuple[StateKey, ActionKey, float]] = []
        self.prior_coefficient = self.prior_scale * self.reward_scale
        self._rng = random.Random(seed)
        self.state_values: dict[StateKey, float] = {}
        self.residuals: dict[tuple[StateKey, ActionKey], float] = {}
        self.visits: dict[tuple[StateKey, ActionKey], int] = {}
        self.episodes_trained = 0
        self.steps = 0
        self.last_episode_truncated = False

    # ----- keys ----------------------------------------------------------------------------

    @staticmethod
    def state_key(context: AssignmentDecisionContext) -> StateKey:
        observation = context.observation
        idle = sum(robot.idle for robot in observation.robots)
        return (_queue_bin(len(observation.pending_tasks)), min(3, idle))

    @staticmethod
    def action_key(context: AssignmentDecisionContext, action: AssignmentAction) -> ActionKey:
        nearest = min((c.pickup_path_distance for c in context.candidates), default=0.0)
        if not isinstance(action, AssignAction):
            return ("wait", _eta_bin(nearest, context.extras))
        for rank, candidate in enumerate(context.candidates):
            if candidate.robot_id == action.robot_id:
                distance = candidate.pickup_path_distance
                return ("assign", rank, _distance_bin(distance, nearest),
                        _risk_bin(candidate.pickup_path_risk_sum, distance),
                        _eta_bin(distance, context.extras))
        raise ValueError("assignment action has no matching candidate features")

    # ----- scoring -------------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        fraction = min(1.0, self.episodes_trained / self.epsilon_decay_episodes)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)

    def _residual(self, state: StateKey, key: ActionKey) -> float:
        value = self.residuals.get((state, key))
        return self.state_values.get(state, 0.0) if value is None else value

    def _scaled_prior(self, context: AssignmentDecisionContext) -> dict[str, float]:
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        return {token: self.prior_coefficient * value for token, value in prior.items()}

    def q_values(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """``Q(s, a)`` per valid action, in scaled reward units."""
        state = self.state_key(context)
        prior = self._scaled_prior(context)
        return {action_token(a): prior[action_token(a)]
                + self._residual(state, self.action_key(context, a))
                for a in context.valid_actions}

    def action_values(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """``Q(s, a)`` per valid action, in unscaled reward units."""
        return {token: value / self.reward_scale for token, value in self.q_values(context).items()}

    def select_action(self, context: AssignmentDecisionContext, *,
                      explore: bool = False) -> AssignmentAction:
        """Greedy on Q (or epsilon-uniform when exploring); a chosen Wait is held
        until the next event (see :class:`WaitHold`)."""
        actions = context.valid_actions
        if not actions:
            raise ValueError("decision context must include at least one valid action")
        if self.hold.active(context):
            return WaitAction()
        if explore and self._rng.random() < self.epsilon:
            action = self._rng.choice(actions)
        else:
            action = select_by_preference(context, self.q_values(context))
        self.hold.update(context, action)
        return action

    def decided_by_learning(self, context: AssignmentDecisionContext) -> bool:
        """Whether learned residuals (hold aside) changed the prior-only choice."""
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        return (select_by_preference(context, self.q_values(context))
                != select_by_preference(context, prior))

    def coverage(self, context: AssignmentDecisionContext) -> dict[str, bool]:
        """``any``: some valid action has a learned entry (E5's weak metric);
        ``full``: every valid action has at least ``min_visits`` updates."""
        state = self.state_key(context)
        counts = [self.visits.get((state, self.action_key(context, a)), 0)
                  for a in context.valid_actions]
        return {"any": any(counts), "full": min(counts) >= self.min_visits}

    # ----- learning ------------------------------------------------------------------------

    def train_episode(self, environment: "TaskAssignmentEnvironment", *, seed: int | None = None,
                      max_steps: int = 300) -> float:
        if seed is None:
            seed = self._rng.randrange(0, 2**32)
        warming = self.episodes_trained < self.value_warmup_episodes
        episode: list[SemiMDPTransition] = []
        total, truncated = run_semi_mdp_episode(
            environment, choose=self._choose,
            store=episode.append if warming else self.update, discount=self.discount,
            reward_scale=self.reward_scale, seed=seed, max_steps=max_steps, hold=self.hold,
        )
        if warming:
            for transition, value in monte_carlo_returns(episode, self.discount):
                state, key, prior = transition.payload
                self._warm.append((state, key, value - prior))
            if self.episodes_trained + 1 == self.value_warmup_episodes:
                self._initialise_from_returns()
        self.last_episode_truncated = truncated
        self.episodes_trained += 1
        return total

    def _initialise_from_returns(self) -> None:
        """Every-visit Monte-Carlo averages of the warm-up residual returns."""
        by_state: dict[StateKey, list[float]] = defaultdict(list)
        by_entry: dict[tuple[StateKey, ActionKey], list[float]] = defaultdict(list)
        for state, key, residual in self._warm:
            by_state[state].append(residual)
            by_entry[(state, key)].append(residual)
        for state, values in by_state.items():
            self.state_values[state] = sum(values) / len(values)
        for entry, values in by_entry.items():
            self.residuals[entry] = sum(values) / len(values)
            self.visits[entry] = len(values)
        self._warm = []

    def _choose(self, context: AssignmentDecisionContext):
        action = self.select_action(context, explore=True)
        prior = self._scaled_prior(context)[action_token(action)]
        return action, (self.state_key(context), self.action_key(context, action), prior)

    def update(self, transition: SemiMDPTransition) -> float:
        """One semi-MDP update; returns the TD error (scaled units)."""
        state, key, prior = transition.payload
        future = 0.0
        if not transition.terminal:
            future = max(self.q_values(transition.next_context).values())
        target = transition.reward + transition.discount * future
        residual_target = target - prior
        baseline = self.state_values.get(state)
        self.state_values[state] = (
            residual_target if baseline is None
            else baseline + self.learning_rate * (residual_target - baseline)
        )
        current = self.residuals.get((state, key))
        if current is None:
            current = residual_target if baseline is None else baseline
        error = residual_target - current
        self.residuals[(state, key)] = current + self.learning_rate * error
        self.visits[(state, key)] = self.visits.get((state, key), 0) + 1
        self.steps += 1
        return error

    # ----- checkpoints ---------------------------------------------------------------------

    def hyperparameters(self) -> dict[str, object]:
        return {
            "learning_rate": self.learning_rate, "discount": self.discount,
            "epsilon_start": self.epsilon_start, "epsilon_end": self.epsilon_end,
            "epsilon_decay_episodes": self.epsilon_decay_episodes,
            "reward_scale": self.reward_scale, "prior_scale": self.prior_scale,
            "risk_weight": self.risk_weight, "wait_margin": self.wait_margin,
            "min_visits": self.min_visits, "value_warmup_episodes": self.value_warmup_episodes,
            "max_hold": self.hold.max_hold,
        }

    def checkpoint_payload(self) -> dict[str, object]:
        """Deterministic JSON payload (rows sorted by their keys)."""
        states = [{"state": list(state), "value": value}
                  for state, value in self.state_values.items()]
        rows = [{"state": list(state), "action": list(key), "residual": value,
                 "visits": self.visits.get((state, key), 0)}
                for (state, key), value in self.residuals.items()]
        states.sort(key=lambda row: repr(row["state"]))
        rows.sort(key=lambda row: (repr(row["state"]), repr(row["action"])))
        return {"format": "tabular-q-v2", "settings": self.hyperparameters(),
                "episodes_trained": self.episodes_trained, "steps": self.steps,
                "state_values": states, "residuals": rows}

    def load_checkpoint_payload(self, payload: dict) -> None:
        if payload.get("format") != "tabular-q-v2":
            raise ValueError("not a v2 tabular checkpoint")
        for key in ("reward_scale", "prior_scale", "risk_weight", "wait_margin"):
            if payload["settings"][key] != self.hyperparameters()[key]:
                raise ValueError(f"checkpoint {key} does not match this agent")
        values, residuals, visits = {}, {}, {}
        for row in payload["state_values"]:
            values[tuple(row["state"])] = float(row["value"])
        for row in payload["residuals"]:
            key = (tuple(row["state"]), tuple(row["action"]))
            residuals[key] = float(row["residual"])
            visits[key] = int(row["visits"])
        if not all(isfinite(v) for v in (*values.values(), *residuals.values())):
            raise ValueError("tabular checkpoint values must be finite")
        self.state_values, self.residuals, self.visits = values, residuals, visits
        self.episodes_trained = int(payload["episodes_trained"])
        self.steps = int(payload["steps"])

    @classmethod
    def from_checkpoint_payload(cls, payload: dict, *,
                                seed: int | None = None) -> "ResidualTabularQ":
        agent = cls(seed=seed, **payload["settings"])
        agent.load_checkpoint_payload(payload)
        return agent


__all__ = ["ResidualTabularQ"]
