"""Invalid cost coefficients must not masquerade as pathfinding failures."""

import pytest

from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.assignment import TaskAssignmentEnvironment
from mapf_warehouse.models import Agent, Warehouse


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_costs_are_rejected_at_planner_and_environment_boundaries(value):
    warehouse = Warehouse(1, 2, set())
    with pytest.raises(ValueError, match="risk_weight.*finite"):
        risk_aware_astar(warehouse, (0, 0), (0, 1), lambda _p: 0.1, value)
    for field in ("risk_weight", "risk_wait_penalty"):
        with pytest.raises(ValueError, match=f"{field}.*finite"):
            plan_whca_window(warehouse, [Agent("robot", (0, 0), (0, 1))],
                             window_size=2, commit_steps=1, risk_at=lambda _p, _t: 0.1,
                             **{field: value})
        with pytest.raises(ValueError, match=f"planning_{field}.*finite"):
            TaskAssignmentEnvironment(warehouse, {"robot": (0, 0)}, arrival_rate=0.1,
                                      arrival_horizon=10, candidate_count=1,
                                      **{f"planning_{field}": value})
