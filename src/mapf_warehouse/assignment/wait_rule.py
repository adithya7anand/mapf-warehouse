"""A non-learned Wait rule on top of risk-aware greedy (drop-14 headroom, drop-15 E5b).

The rule reads only dispatcher-side information: the candidate pickup distances
and the static estimated time at which each busy robot could reach the oldest
task's pickup (:class:`~mapf_warehouse.assignment.state.DecisionExtras`). It is a
comparison for the learned Wait residuals, not a proposed method.
"""

from mapf_warehouse.assignment.baselines import RiskAwareGreedy
from mapf_warehouse.assignment.semi_mdp import WaitHold, is_decision
from mapf_warehouse.assignment.state import (
    AssignmentAction,
    AssignmentDecisionContext,
    WaitAction,
)


class BusyRobotWaitRule:
    """Risk-aware greedy that waits while a busy robot would reach the pickup sooner.

    At a decision (a queued task and an idle candidate), the rule takes
    risk-aware greedy's robot unless some busy robot's static ETA to the pickup
    (cells left on its task plus cells from its delivery to the pickup) is
    strictly below that robot's pickup distance; then it waits. A Wait is held
    until the next event or for at most ``max_hold`` ticks, as the v2 learners
    hold theirs (:class:`~mapf_warehouse.assignment.semi_mdp.WaitHold`).
    """

    def __init__(self, risk_weight: float = 5.0, max_hold: int = 5) -> None:
        self.risk_weight = float(risk_weight)
        self.greedy = RiskAwareGreedy(risk_weight)
        self.hold = WaitHold(max_hold)

    def select_action(self, context: AssignmentDecisionContext, *,
                      explore: bool = False) -> AssignmentAction:
        del explore
        if self.hold.active(context):
            return WaitAction()
        action = self.greedy.select_action(context)
        if is_decision(context) and context.extras is None:
            raise ValueError("the busy-robot rule needs a rich decision context")
        if is_decision(context) and context.extras.busy_robots:
            chosen = next(c for c in context.candidates if c.robot_id == action.robot_id)
            eta = min(robot.pickup_eta for robot in context.extras.busy_robots)
            if eta < chosen.pickup_path_distance:
                action = WaitAction()
        self.hold.update(context, action)
        return action


__all__ = ["BusyRobotWaitRule"]
