"""v2 policy search: a linear residual on the greedy prior, trained by evolution strategies.

The policy scores every valid action (Wait included) as

    score(s, a) = c * (g(s, a) + theta . z(s, a)),

where ``g`` is the risk-aware greedy prior (:mod:`.prior`) and ``c`` its scale
in reward units. ``z`` standardises the raw features ``phi``: the v2 action
row (:mod:`.features`) followed by the state vector multiplied by the action's
Wait flag (so the residual can make Wait depend on the queue and the fleet).
Each raw feature is centred and scaled with fixed constants
(:data:`FEATURE_MEANS`, :data:`FEATURE_SCALES`) on the rows where it applies
(assignment rows for robot features, Wait rows for Wait features) and is 0
elsewhere; the Wait flag itself stays 0/1, so only its weight moves the
overall tendency to wait. ``theta`` is in greedy-cost units (task-ticks) per
standard deviation; ``theta = 0`` is exactly the prior-only control, i.e.
risk-aware greedy. A chosen Wait is held until the next event
(:class:`~mapf_warehouse.assignment.semi_mdp.WaitHold`).

Training is antithetic evolution strategies (Salimans et al. 2017) with common
random numbers (the fixed-scenario idea of PEGASUS, Ng & Jordan 2000): each
training episode draws a direction ``eps ~ N(0, I)`` and runs the same
scenario (seed and load) twice, with ``theta + sigma * eps`` and
``theta - sigma * eps``. The two returns share every random draw that does
not depend on the decisions, so their difference measures the direction
itself. After ``population`` episodes, ``theta`` moves along

    learning_rate * sum_i u_i eps_i / population,
    u_i = sign(d_i) * rank(|d_i|) / population,   d_i = F_i^+ - F_i^-,

a sign-preserving rank transform (fitness shaping, as in Salimans et al.
2017): one catastrophic pair cannot outweigh the others, and loads with
larger returns do not dominate by scale alone. Because the features are
standardised, a feature that varies little is explored as much as one that
varies a lot, and no direction shifts the overall Wait tendency except the
Wait flag's weight. Whole-episode returns are the
objective, so a policy that waits consistently is credited for the waiting it
does over many decisions: one-step targets (TD or rollouts) cannot separate
this from noise.

``search_parameters`` restricts the search to the named weights (the others
stay 0). The default, :data:`WAIT_PARAMETERS`, searches only the weights that
act on Wait rows: the policy then decides *when to wait*, and whenever it
assigns, its robot choice is exactly risk-aware greedy's. This is where the
drop-14 headroom diagnostic found the room (waiting for a busy robot that will
be free sooner), and the 16 Wait weights give far less noisy ES directions
than all 25 (pass :data:`PARAMETER_NAMES` to search every weight). The default
``sigma`` and ``learning_rate`` are the values chosen in the drop-14 pilots.
"""

import json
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
    check_prior_settings,
    prior_scores,
    select_by_preference,
)
from mapf_warehouse.assignment.semi_mdp import WaitHold
from mapf_warehouse.assignment.state import (
    AssignmentAction,
    AssignmentDecisionContext,
    WaitAction,
)

if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment

FORMAT = "es-v2"
PARAMETER_NAMES = (*ACTION_FEATURES, *(f"wait_x_{name}" for name in STATE_FEATURES))
# Action-row features that are non-zero only on assignment rows (robot choice).
ASSIGNMENT_PARAMETERS = (
    "rank", "d_over_d_min_plus_1", "d_over_diameter", "path_risk_mean", "path_risk_max",
    "idle_time", "greedy_cost_gap", "greedy_cost_over_diameter", "busy_eta_vs_d",
)
# Weights that act only on Wait rows: the Wait flag, the two Wait-row action features and
# every Wait x state product (the default search set).
WAIT_PARAMETERS = tuple(name for name in PARAMETER_NAMES if name not in ASSIGNMENT_PARAMETERS)
# Fixed input standardisation: the mean and standard deviation of each feature over the
# rows on which it applies (assignment rows for robot features, Wait rows for Wait
# features; 0 and 1 for the Wait flag), measured once on risk-aware greedy decisions
# with two or more valid actions in the first four training episodes of training seed
# 10000 at each small-map load (0.08 and 0.22): 2,309 action rows, 840 of them Wait
# rows. Standard deviations are floored at 0.05.
FEATURE_MEANS = np.asarray([
    0.0, 0.296, 0.226, 0.407, 0.382, 0.713, 0.37, 0.143, 0.645, 0.464, 0.271, 0.429,
    0.443, 0.612, 0.473, 0.527, 0.528, 0.29, 0.441, 0.583, 0.349, 0.558, 0.429, 0.046, 0.399,
])
FEATURE_SCALES = np.asarray([
    1.0, 0.378, 0.169, 0.219, 0.191, 0.297, 0.337, 0.272, 0.325, 0.43, 0.32, 0.419,
    0.232, 0.223, 0.279, 0.279, 0.09, 0.315, 0.209, 0.291, 0.223, 0.336, 0.419, 0.121, 0.306,
])


class ResidualEvolutionStrategy:
    """Linear residual policy trained by antithetic ES (see the module docstring)."""

    def __init__(
        self,
        *,
        sigma: float = 0.25,
        learning_rate: float = 0.25,
        population: int = 8,
        reward_scale: float = 0.01,
        prior_scale: float = 1.0,
        risk_weight: float = 5.0,
        wait_margin: float = 1.0,
        max_hold: int = 5,
        candidate_count: int = 3,
        search_parameters: tuple[str, ...] | list[str] = WAIT_PARAMETERS,
        seed: int | None = None,
    ) -> None:
        check_prior_settings(risk_weight, prior_scale, wait_margin)
        if not (np.isfinite(sigma) and sigma > 0 and np.isfinite(learning_rate)
                and learning_rate > 0):
            raise ValueError("sigma and learning_rate must be finite and positive")
        if population < 2 or candidate_count <= 0:
            raise ValueError("population must be at least 2 and candidate_count positive")
        if not np.isfinite(reward_scale) or reward_scale <= 0:
            raise ValueError("reward_scale must be finite and positive")
        self.sigma = float(sigma)
        self.learning_rate = float(learning_rate)
        self.population = int(population)
        self.reward_scale = float(reward_scale)
        self.prior_scale = float(prior_scale)
        self.risk_weight = float(risk_weight)
        self.wait_margin = float(wait_margin)
        self.candidate_count = int(candidate_count)
        self.prior_coefficient = self.prior_scale * self.reward_scale
        self.hold = WaitHold(max_hold)
        unknown = set(search_parameters) - set(PARAMETER_NAMES)
        if unknown or not search_parameters:
            raise ValueError(f"search_parameters must name ES weights: {sorted(unknown)}")
        self.search_parameters = tuple(n for n in PARAMETER_NAMES if n in search_parameters)
        self.search_mask = np.asarray([float(n in self.search_parameters)
                                       for n in PARAMETER_NAMES])
        self.theta = np.zeros(len(PARAMETER_NAMES))
        self.episodes_trained = 0
        self.generations = 0
        self.last_episode_truncated = False
        self.last_step_norm = 0.0
        self._pairs: list[tuple[np.ndarray, float, float]] = []
        self._rng = np.random.default_rng(seed)

    # ----- scoring -------------------------------------------------------------------------

    @property
    def epsilon(self) -> float:
        """No action noise: ES explores in parameter space (``sigma``)."""
        return 0.0

    def raw_features(self, context: AssignmentDecisionContext
                     ) -> tuple[np.ndarray, tuple[str, ...]]:
        """``phi(s, a)`` for every valid action (rows in ``valid_actions`` order)."""
        state, rows, tokens = encode_decision(context, risk_weight=self.risk_weight,
                                              candidate_count=self.candidate_count)
        waits = rows[:, :1]  # column 0 is the Wait flag
        return np.concatenate([rows, waits * state[None, :]], axis=1), tokens

    def features(self, context: AssignmentDecisionContext) -> tuple[np.ndarray, tuple[str, ...]]:
        """Standardised ``z(s, a)``: centred and scaled where each feature applies, else 0."""
        phi, tokens = self.raw_features(context)
        waits = phi[:, :1]
        active = np.where(WAIT_FEATURES[None, :], waits, 1.0 - waits)
        z = active * (phi - FEATURE_MEANS) / FEATURE_SCALES
        z[:, 0] = phi[:, 0]
        return z, tokens

    def _scores(self, context: AssignmentDecisionContext,
                theta: np.ndarray) -> dict[str, float]:
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        phi, tokens = self.features(context)
        residual = phi @ theta
        return {token: self.prior_coefficient * (prior[token] + float(residual[i]))
                for i, token in enumerate(tokens)}

    def preferences(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """Prior plus linear residual per valid action, in scaled reward units."""
        return self._scores(context, self.theta)

    def action_values(self, context: AssignmentDecisionContext) -> dict[str, float]:
        """The preferences in unscaled reward units (relative scores, not returns)."""
        return {token: value / self.reward_scale
                for token, value in self.preferences(context).items()}

    def _act(self, context: AssignmentDecisionContext, theta: np.ndarray,
             hold: WaitHold) -> AssignmentAction:
        if not context.valid_actions:
            raise ValueError("decision context must include at least one valid action")
        if hold.active(context):
            return WaitAction()
        if len(context.valid_actions) == 1 or not theta.any():
            scores = prior_scores(context, risk_weight=self.risk_weight,
                                  wait_margin=self.wait_margin)
        else:
            scores = self._scores(context, theta)
        action = select_by_preference(context, scores)
        hold.update(context, action)
        return action

    def select_action(self, context: AssignmentDecisionContext, *,
                      explore: bool = False) -> AssignmentAction:
        """The current policy (``theta``); ``explore`` changes nothing (see :attr:`epsilon`)."""
        del explore
        return self._act(context, self.theta, self.hold)

    def decided_by_learning(self, context: AssignmentDecisionContext) -> bool:
        """Whether the residual (hold aside) changes the prior-only choice."""
        prior = prior_scores(context, risk_weight=self.risk_weight, wait_margin=self.wait_margin)
        control = select_by_preference(context, prior)
        return select_by_preference(context, self.preferences(context)) != control

    # ----- learning ------------------------------------------------------------------------

    def episode_return(self, environment: "TaskAssignmentEnvironment", theta: np.ndarray, *,
                       seed: int, max_steps: int) -> tuple[float, bool]:
        """Unscaled return of one exploration-free episode with ``theta``; and truncation."""
        environment.reset(seed=seed)
        hold = WaitHold(self.hold.max_hold)
        total = 0.0
        for _ in range(max_steps):
            transition = environment.step(self._act(environment.decision_context(), theta, hold))
            total += transition.reward
            if transition.done:
                return total, False
        return total, True

    def train_episode(self, environment: "TaskAssignmentEnvironment", *, seed: int | None = None,
                      max_steps: int = 300) -> float:
        """One antithetic pair on one scenario; returns the pair's mean unscaled return."""
        if seed is None:
            seed = int(self._rng.integers(0, 2**32))
        direction = self._rng.standard_normal(len(self.theta))
        offset = self.sigma * self.search_mask * direction
        plus, cut_plus = self.episode_return(environment, self.theta + offset,
                                             seed=seed, max_steps=max_steps)
        minus, cut_minus = self.episode_return(environment, self.theta - offset,
                                               seed=seed, max_steps=max_steps)
        self.last_episode_truncated = cut_plus or cut_minus
        self._pairs.append((direction, plus, minus))
        self.episodes_trained += 1
        if len(self._pairs) == self.population:
            self.update()
        return (plus + minus) / 2.0

    @staticmethod
    def utilities(differences: np.ndarray) -> np.ndarray:
        """``sign(d) * rank(|d|) / n`` with ranks 1..n (ties share their mean rank)."""
        magnitude = np.abs(differences)
        order = magnitude.argsort(kind="stable")
        ranks = np.empty(len(differences))
        ranks[order] = np.arange(1, len(differences) + 1)
        for value in np.unique(magnitude):
            tied = magnitude == value
            ranks[tied] = ranks[tied].mean()
        return np.sign(differences) * ranks / len(differences)

    def update(self) -> None:
        """One ES step from the collected pairs (none moves ``theta`` if all tied)."""
        directions = np.stack([d for d, _, _ in self._pairs])
        differences = np.asarray([p - m for _, p, m in self._pairs])
        self._pairs.clear()
        self.generations += 1
        step = (self.learning_rate * self.utilities(differences) @ directions
                / len(differences) * self.search_mask)
        self.theta += step
        self.last_step_norm = float(np.linalg.norm(step))

    # ----- checkpoints ---------------------------------------------------------------------

    def hyperparameters(self) -> dict[str, object]:
        return {
            "sigma": self.sigma, "learning_rate": self.learning_rate,
            "population": self.population, "reward_scale": self.reward_scale,
            "prior_scale": self.prior_scale, "risk_weight": self.risk_weight,
            "wait_margin": self.wait_margin, "max_hold": self.hold.max_hold,
            "candidate_count": self.candidate_count,
            "search_parameters": list(self.search_parameters),
        }

    def save(self, path: str | Path) -> None:
        """Parameters (with their feature names), counters and settings."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream, format=np.asarray(FORMAT), feature_version=np.asarray(FEATURE_VERSION),
                settings_json=np.asarray(json.dumps(self.hyperparameters(), sort_keys=True)),
                parameter_names=np.asarray(PARAMETER_NAMES), theta=self.theta,
                episodes_trained=np.asarray(self.episodes_trained),
                generations=np.asarray(self.generations))

    def load(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["format"]) != FORMAT:
                raise ValueError("not a v2 ES checkpoint")
            if str(payload["feature_version"]) != FEATURE_VERSION:
                raise ValueError("checkpoint was trained on a different feature version")
            if tuple(str(n) for n in payload["parameter_names"]) != PARAMETER_NAMES:
                raise ValueError("checkpoint parameters do not match this feature layout")
            settings = json.loads(str(payload["settings_json"]))
            for key in ("reward_scale", "prior_scale", "risk_weight", "wait_margin",
                        "max_hold", "candidate_count"):
                if settings[key] != self.hyperparameters()[key]:
                    raise ValueError(f"checkpoint {key} does not match this agent")
            theta = np.asarray(payload["theta"], dtype=float)
            if theta.shape != (len(PARAMETER_NAMES),) or not np.isfinite(theta).all():
                raise ValueError("checkpoint theta must be a finite vector matching parameter_names")
            episodes_trained = int(payload["episodes_trained"])
            generations = int(payload["generations"])
            self.theta = theta.copy()
            self.episodes_trained = episodes_trained
            self.generations = generations

    @classmethod
    def from_checkpoint(cls, path: str | Path, *,
                        seed: int | None = None) -> "ResidualEvolutionStrategy":
        """Rebuild an agent with the checkpoint's own settings, then load its parameters."""
        with np.load(path, allow_pickle=False) as payload:
            settings = json.loads(str(payload["settings_json"]))
        agent = cls(seed=seed, **settings)
        agent.load(path)
        return agent


# Features that apply on Wait rows (the Wait flag itself is handled separately).
WAIT_FEATURES = np.asarray([name.startswith("wait_") for name in PARAMETER_NAMES])
if not len(FEATURE_MEANS) == len(FEATURE_SCALES) == len(PARAMETER_NAMES):  # pragma: no cover
    raise ImportError("FEATURE_MEANS and FEATURE_SCALES must match PARAMETER_NAMES")

__all__ = ["ASSIGNMENT_PARAMETERS", "FEATURE_MEANS", "FEATURE_SCALES", "PARAMETER_NAMES",
           "WAIT_PARAMETERS", "ResidualEvolutionStrategy"]
