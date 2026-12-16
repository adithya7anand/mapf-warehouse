"""Per-decision bookkeeping for M2 policies, shared by replays and live episodes.

:class:`DecisionRecorder` counts what every tick offered and how the policy
decided: real choices, forced and voluntary waits, agreement with nearest and
risk-aware greedy, candidate score gaps, tabular coverage, extra pickup
distance, utilisation and decisions where a busy robot could reach the pickup
sooner than greedy's robot. Drop-14's ``m2_diagnostics`` replays use it on
frozen cases; drop-15's E5b records it inside every evaluation episode
(``run_episode(..., decisions=True)``), so no replay is needed.

The recorder reads the decision context and the transition only. It asks the
policy for scores (``action_values``) and, for v2 learners, whether learning
changed the prior's choice; both are side-effect free. It never calls the
policy's ``select_action`` (that would advance a held Wait).
"""

import statistics

from mapf_warehouse.assignment.baselines import NearestRobotGreedy, RiskAwareGreedy
from mapf_warehouse.assignment.q_learning import TabularQLearning
from mapf_warehouse.assignment.state import AssignAction, WaitAction

DEFINITIONS = {
    "ticks": "simulated ticks replayed (700 for every E5 case)",
    "ticks_no_idle_robot": "ticks whose decision found no idle robot (busy fleet)",
    "ticks_empty_queue": "ticks with no queued task (Wait is the only action, nothing to do)",
    "forced_waits": "ticks with a queued task but no idle candidate robot (Wait is forced)",
    "assignable_decisions": "ticks with a queued task and at least one candidate robot",
    "real_choices": "assignable decisions with two or more candidate robots",
    "voluntary_waits": "assignable decisions where the policy chose Wait",
    "agree_nearest": "assignable decisions where the policy chose nearest greedy's action",
    "agree_risk_aware": "assignable decisions where the policy chose risk-aware greedy's action",
    "q_gap_rel": "real choices: (best - second-best candidate score) / |best score|; "
                 "learned policies only; reported as the episode median and mean",
    "tabular_learned_comparison": "tabular real choices whose chosen action and at least one "
                                  "other valid action have learned table entries",
    "tabular_chose_unvisited": "tabular real choices where an unvisited action (default value) won",
    "tabular_all_unvisited": "tabular real choices with no learned entry (first-action tie-break)",
    "tabular_full_coverage": "tabular real choices where every valid action has a learned entry",
    "tabular_any_coverage": "tabular real choices where any valid action has a learned entry "
                            "(the weak definition behind E5's saved table_coverage)",
    "extra_pickup_distance": "sum over assignments of chosen pickup distance minus the nearest "
                             "candidate's distance (cells)",
    "assignments_extra_ge4": "assignments whose robot was 4 or more cells farther than the nearest",
    "busy_sooner": "assignable decisions where some busy robot's static ETA to the pickup "
                   "(cells left on its task + cells from its delivery to the pickup) is "
                   "below risk-aware greedy's chosen pickup distance",
    "utilisation_measurement": "busy robot-ticks / (fleet size x measured ticks), ticks 101-700",
    "tabular_any_coverage_assignable": "tabular assignable decisions where any valid action has a "
                                       "learned entry (exactly E5's saved table_coverage "
                                       "numerator; drop-15)",
    "v2_table_any_coverage": "tabular v2 real choices where some valid action has a learned "
                             "entry (drop-15)",
    "v2_table_full_coverage": "tabular v2 real choices where every valid action has at least "
                              "min_visits updates (drop-15)",
}

COUNTERS = (
    "ticks", "ticks_no_idle_robot", "ticks_empty_queue", "forced_waits",
    "assignable_decisions", "real_choices", "voluntary_waits", "voluntary_waits_real_choice",
    "assignments", "agree_nearest", "agree_risk_aware", "agree_nearest_real_choice",
    "agree_risk_aware_real_choice", "extra_pickup_distance", "assignments_extra_gt0",
    "assignments_extra_ge4", "busy_sooner", "busy_sooner_real_choice",
    "tabular_learned_comparison", "tabular_chose_unvisited", "tabular_all_unvisited",
    "tabular_only_chosen_visited", "tabular_full_coverage", "tabular_any_coverage",
    "learned_decided", "q_gap_decisions",
    # drop-15 additions (zero for every policy they do not apply to)
    "tabular_any_coverage_assignable", "v2_table_any_coverage", "v2_table_full_coverage",
)


def action_token(action) -> str:
    return "wait" if isinstance(action, WaitAction) else f"assign:{action.robot_id}"


def policy_scores(policy, context) -> dict[str, float] | None:
    """Policy scores per valid action, or ``None`` for rules without scores."""
    if isinstance(policy, TabularQLearning):
        return {action_token(a): policy._value(context, a) for a in context.valid_actions}
    if hasattr(policy, "action_values"):
        return {str(k): float(v) for k, v in policy.action_values(context).items()}
    return None


def tabular_category(policy: TabularQLearning, context, action) -> dict[str, int]:
    state = policy._state_key(context)
    visited = {action_token(a): (state, policy._action_key(context, a)) in policy.q_values
               for a in context.valid_actions}
    chosen = visited[action_token(action)]
    others = sum(v for k, v in visited.items() if k != action_token(action))
    return {
        "tabular_any_coverage": int(any(visited.values())),
        "tabular_full_coverage": int(all(visited.values())),
        "tabular_all_unvisited": int(not any(visited.values())),
        "tabular_chose_unvisited": int(not chosen and any(visited.values())),
        "tabular_learned_comparison": int(chosen and others > 0),
        "tabular_only_chosen_visited": int(chosen and others == 0),
    }


class DecisionRecorder:
    """Counts one episode's decisions; call :meth:`observe` before and
    :meth:`after_step` after every environment step.

    ``busy_sooner`` needs the rich decision context (``environment.rich_context``);
    without it those counters stay 0.
    """

    def __init__(self, config, policy, fleet_size: int) -> None:
        self.config = config
        self.policy = policy
        self.fleet_size = fleet_size
        self.nearest = NearestRobotGreedy()
        self.risk_aware = RiskAwareGreedy(config.policy_risk_weight)
        self.counts = dict.fromkeys(COUNTERS, 0)
        self.gaps: list[float] = []
        self.total_reward = 0.0
        self.completed = 0
        self.busy_robot_ticks = 0
        self.measured_ticks = 0

    def observe(self, context, action) -> None:
        counts, policy = self.counts, self.policy
        observation = context.observation
        counts["ticks"] += 1
        if not any(robot.idle for robot in observation.robots):
            counts["ticks_no_idle_robot"] += 1
        candidates = context.candidates
        if not observation.pending_tasks:
            counts["ticks_empty_queue"] += 1
            return
        if not candidates:
            counts["forced_waits"] += 1
            return
        real = len(candidates) >= 2
        counts["assignable_decisions"] += 1
        counts["real_choices"] += real
        if isinstance(policy, TabularQLearning):
            state = policy._state_key(context)
            counts["tabular_any_coverage_assignable"] += any(
                (state, policy._action_key(context, a)) in policy.q_values
                for a in context.valid_actions)
        nearest_action = self.nearest.select_action(context)
        risk_action = self.risk_aware.select_action(context)
        counts["agree_nearest"] += action == nearest_action
        counts["agree_risk_aware"] += action == risk_action
        if real:
            counts["agree_nearest_real_choice"] += action == nearest_action
            counts["agree_risk_aware_real_choice"] += action == risk_action
        distances = {c.robot_id: c.pickup_path_distance for c in candidates}
        nearest_distance = min(distances.values())
        if isinstance(action, WaitAction):
            counts["voluntary_waits"] += 1
            counts["voluntary_waits_real_choice"] += real
        else:
            extra = distances[action.robot_id] - nearest_distance
            counts["assignments"] += 1
            counts["extra_pickup_distance"] += extra
            counts["assignments_extra_gt0"] += extra > 0
            counts["assignments_extra_ge4"] += extra >= 4
        if isinstance(risk_action, AssignAction) and context.extras is not None:
            greedy_distance = distances[risk_action.robot_id]
            sooner = any(b.pickup_eta < greedy_distance for b in context.extras.busy_robots)
            counts["busy_sooner"] += sooner
            counts["busy_sooner_real_choice"] += sooner and real
        if real:
            scores = policy_scores(policy, context)
            if scores is not None:
                ranked = sorted((scores[action_token(AssignAction(c.robot_id))]
                                 for c in candidates), reverse=True)
                if abs(ranked[0]) > 1e-12:
                    self.gaps.append((ranked[0] - ranked[1]) / abs(ranked[0]))
                    counts["q_gap_decisions"] += 1
            if isinstance(policy, TabularQLearning):
                for key, value in tabular_category(policy, context, action).items():
                    counts[key] += value
            elif hasattr(policy, "decided_by_learning"):
                counts["learned_decided"] += bool(policy.decided_by_learning(context))
            if hasattr(policy, "coverage"):
                coverage = policy.coverage(context)
                counts["v2_table_any_coverage"] += bool(coverage["any"])
                counts["v2_table_full_coverage"] += bool(coverage["full"])

    def after_step(self, transition) -> None:
        self.total_reward += transition.reward
        self.completed += len(transition.info["completed_task_ids"])
        tick = transition.observation.tick
        if self.config.warmup_steps < tick <= self.config.arrival_horizon:
            self.measured_ticks += 1
            self.busy_robot_ticks += sum(not r.idle for r in transition.observation.robots)

    def row(self) -> dict:
        """Counters, episode totals and the derived per-episode rates."""
        counts = self.counts
        return {
            **counts,
            "total_reward": self.total_reward, "tasks_completed": self.completed,
            "ticks_no_idle_fraction": counts["ticks_no_idle_robot"] / counts["ticks"]
            if counts["ticks"] else None,
            "utilisation_measurement": self.busy_robot_ticks
            / (self.fleet_size * self.measured_ticks) if self.measured_ticks else None,
            "mean_extra_pickup_distance": counts["extra_pickup_distance"] / counts["assignments"]
            if counts["assignments"] else None,
            "q_gap_rel_median": statistics.median(self.gaps) if self.gaps else None,
            "q_gap_rel_mean": statistics.fmean(self.gaps) if self.gaps else None,
        }


__all__ = ["COUNTERS", "DEFINITIONS", "DecisionRecorder", "action_token", "policy_scores",
           "tabular_category"]
