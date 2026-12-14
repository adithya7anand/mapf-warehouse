"""Map-relative, policy-visible features for the v2 learners.

Everything here is computed from an :class:`AssignmentDecisionContext` built
with ``rich_context=True``: the queue, robot snapshots, candidate pickup paths
with their estimated risk, and :class:`DecisionExtras` (busy-robot progress and
static distances). No function receives the environment, so no feature can
read the hidden congestion state. Distances are divided by the map diameter
so features keep the same range on the small map and the warehouse maps.
"""

from math import log1p

import numpy as np

from mapf_warehouse.assignment.prior import action_token, greedy_cost
from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentDecisionContext,
    DecisionExtras,
)

FEATURE_VERSION = "v2-1"
STATE_FEATURES = (
    "queue_log", "unfinished_log", "idle_fraction", "busy_fraction", "mean_risk",
    "task_age", "task_trip_over_diameter", "candidates_fraction", "d_min_over_diameter",
    "c_min_over_diameter", "busy_eta_vs_d_min", "busy_sooner_fraction",
    "busy_time_to_free_over_diameter",
)
ACTION_FEATURES = (
    "is_wait", "rank", "d_over_d_min_plus_1", "d_over_diameter", "path_risk_mean",
    "path_risk_max", "idle_time", "greedy_cost_gap", "greedy_cost_over_diameter",
    "busy_eta_vs_d", "wait_queue_behind", "wait_busy_eta_vs_d_min",
)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _require_extras(context: AssignmentDecisionContext) -> DecisionExtras:
    if context.extras is None:
        raise ValueError("v2 learners need a decision context built with rich_context=True")
    return context.extras


def _eta_vs(distance: float, extras: DecisionExtras) -> float:
    """Best busy-robot pickup ETA relative to ``distance``; 1.0 when none is busy."""
    if not extras.busy_robots:
        return 1.0
    eta = min(robot.pickup_eta for robot in extras.busy_robots)
    return _clip((eta - distance) / (distance + 1.0), -1.0, 3.0) / 3.0


def encode_decision(
    context: AssignmentDecisionContext,
    *,
    risk_weight: float = 5.0,
    candidate_count: int = 3,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """State vector, one action row per valid action, and the rows' action tokens."""
    extras = _require_extras(context)
    observation = context.observation
    _tick, _horizon, queue, unfinished, idle, busy, _age, mean_risk = (
        observation.global_features
    )
    fleet = max(1, len(observation.robots))
    norm = log1p(10.0 + fleet)
    diameter = max(1.0, extras.map_diameter)
    candidates = {c.robot_id: c for c in context.candidates}
    costs = {rid: greedy_cost(c, risk_weight) for rid, c in candidates.items()}
    d_min = min((c.pickup_path_distance for c in candidates.values()), default=0.0)
    c_min = min(costs.values(), default=0.0)
    sooner = (
        sum(robot.pickup_eta < d_min for robot in extras.busy_robots) / fleet
        if candidates else 0.0
    )
    time_to_free = min((robot.time_to_free for robot in extras.busy_robots), default=diameter)
    state = np.asarray([
        log1p(max(0.0, queue)) / norm,
        log1p(max(0.0, unfinished)) / norm,
        idle / fleet,
        busy / fleet,
        mean_risk,
        extras.task_age / (extras.task_age + diameter),
        _clip(extras.task_trip_distance / diameter, 0.0, 1.0),
        len(candidates) / max(1, candidate_count),
        _clip(d_min / diameter, 0.0, 1.0),
        _clip(c_min / diameter, 0.0, 2.0) / 2.0,
        _eta_vs(d_min, extras),
        sooner,
        _clip(time_to_free / diameter, 0.0, 1.0),
    ], dtype=float)
    ranks = {c.robot_id: index for index, c in enumerate(context.candidates)}
    rows, tokens = [], []
    for action in context.valid_actions:
        tokens.append(action_token(action))
        row = np.zeros(len(ACTION_FEATURES), dtype=float)
        if isinstance(action, AssignAction):
            candidate = candidates[action.robot_id]
            distance = candidate.pickup_path_distance
            row[1] = ranks[action.robot_id] / max(1, candidate_count - 1)
            row[2] = _clip(distance / (d_min + 1.0), 0.0, 5.0) / 5.0
            row[3] = _clip(distance / diameter, 0.0, 1.0)
            row[4] = _clip(candidate.pickup_path_risk_sum / (distance + 1.0), 0.0, 1.0)
            row[5] = candidate.pickup_path_risk_max
            row[6] = candidate.robot_idle_time / (candidate.robot_idle_time + diameter)
            row[7] = _clip((costs[action.robot_id] - c_min) / (c_min + 1.0), 0.0, 5.0) / 5.0
            row[8] = _clip(costs[action.robot_id] / diameter, 0.0, 2.0) / 2.0
            row[9] = _eta_vs(distance, extras)
        else:
            row[0] = 1.0
            row[10] = log1p(max(0.0, len(observation.pending_tasks) - 1.0)) / norm
            row[11] = _eta_vs(d_min, extras) if candidates else 1.0
        rows.append(row)
    return state, np.stack(rows), tuple(tokens)


__all__ = ["ACTION_FEATURES", "FEATURE_VERSION", "STATE_FEATURES", "encode_decision"]
