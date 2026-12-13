"""Risk-aware greedy prior shared by the v2 learners, and the prior-only control.

The v2 learners score an action as ``Q(s, a) = kappa * g(s, a) + residual(s, a)``.
The prior ``g`` is the risk-aware greedy cost ``-(d_i + alpha * R_i)``, shifted by
the best candidate's cost so the greedy choice scores exactly 0; a per-state
shift changes no comparison. Wait scores ``-wait_margin``, strictly below the
best assignment, whenever an idle candidate exists, and 0 when Wait is the only
action. With no residual, :func:`select_by_preference` therefore picks exactly
what :class:`~mapf_warehouse.assignment.baselines.RiskAwareGreedy` picks:

- the minimum cost ``d + alpha * R`` scores exactly 0, and any larger cost scores
  strictly below 0 (IEEE subtraction of unequal floats is never 0);
- exact cost ties stay exact, and both rules then prefer the shorter pickup
  distance, then the lower robot ID (string order).

Sources: look-ahead advice and Q-value initialisation (Wiewiora 2003; Wiewiora,
Cottrell and Elkan 2003); residual policy learning (Silver et al. 2018;
Johannink et al. 2019).
"""

from collections.abc import Mapping
from math import isfinite

from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    CandidateFeatures,
    WaitAction,
)

WAIT = "wait"


def action_token(action: AssignmentAction) -> str:
    """Stable string key for an action (shared by all v2 scores and diagnostics)."""
    if isinstance(action, WaitAction):
        return WAIT
    if isinstance(action, AssignAction):
        return f"assign:{action.robot_id}"
    raise TypeError(f"unsupported action type: {type(action).__name__}")


def greedy_cost(candidate: CandidateFeatures, risk_weight: float) -> float:
    """Risk-aware greedy cost, with RiskAwareGreedy's exact operation order."""
    return candidate.pickup_path_distance + risk_weight * candidate.pickup_path_risk_sum


def prior_scores(
    context: AssignmentDecisionContext,
    *,
    risk_weight: float = 5.0,
    wait_margin: float = 1.0,
) -> dict[str, float]:
    """``g(s, a)`` for every valid action: 0 for the greedy choice, below 0 otherwise."""
    costs = {
        candidate.robot_id: greedy_cost(candidate, risk_weight)
        for candidate in context.candidates
    }
    best = min(costs.values()) if costs else None
    scores: dict[str, float] = {}
    for action in context.valid_actions:
        token = action_token(action)
        if isinstance(action, WaitAction):
            scores[token] = -wait_margin if best is not None else 0.0
        else:
            if action.robot_id not in costs:
                raise ValueError("valid assignment has no candidate features")
            scores[token] = -(costs[action.robot_id] - best)
    return scores


def select_by_preference(
    context: AssignmentDecisionContext,
    preference: Mapping[str, float],
) -> AssignmentAction:
    """Highest preference; ties go to an assignment, then the shorter pickup path,
    then the lower robot ID. Wait is chosen only when it scores strictly higher."""
    actions = context.valid_actions
    if not actions:
        raise ValueError("decision context must include at least one valid action")
    distances = {c.robot_id: c.pickup_path_distance for c in context.candidates}

    def key(action: AssignmentAction):
        value = preference[action_token(action)]
        if not isfinite(value):
            raise ValueError("action preferences must be finite")
        if isinstance(action, WaitAction):
            return (-value, 1, float("inf"), "")
        return (-value, 0, distances[action.robot_id], action.robot_id)

    return min(actions, key=key)


class PriorOnlyPolicy:
    """Prior-only control: the v2 scoring rule with the learned residual set to 0.

    It reproduces risk-aware greedy exactly, ties included, and needs no
    training or checkpoint. ``prior_scale`` (kappa) and ``wait_margin`` are
    accepted so the control shares the learners' scoring path.
    """

    def __init__(
        self,
        risk_weight: float = 5.0,
        *,
        prior_scale: float = 1.0,
        wait_margin: float = 1.0,
    ) -> None:
        check_prior_settings(risk_weight, prior_scale, wait_margin)
        self.risk_weight = float(risk_weight)
        self.prior_scale = float(prior_scale)
        self.wait_margin = float(wait_margin)

    def preferences(self, context: AssignmentDecisionContext) -> dict[str, float]:
        scores = prior_scores(context, risk_weight=self.risk_weight,
                              wait_margin=self.wait_margin)
        return {token: self.prior_scale * value for token, value in scores.items()}

    def select_action(
        self,
        context: AssignmentDecisionContext,
        *,
        explore: bool = False,
    ) -> AssignmentAction:
        del explore
        return select_by_preference(context, self.preferences(context))


def check_prior_settings(risk_weight: float, prior_scale: float, wait_margin: float) -> None:
    """Validate kappa, alpha and the Wait margin.

    ``prior_scale`` must keep ``prior_scale * x`` strictly negative for every
    negative cost gap ``x`` the maps can produce, so it may not be tiny.
    """
    if not isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    if not isfinite(prior_scale) or prior_scale < 1e-6:
        raise ValueError("prior_scale must be finite and at least 1e-6")
    if not isfinite(wait_margin) or wait_margin <= 0:
        raise ValueError("wait_margin must be finite and positive")


__all__ = [
    "WAIT",
    "PriorOnlyPolicy",
    "action_token",
    "check_prior_settings",
    "greedy_cost",
    "prior_scores",
    "select_by_preference",
]
