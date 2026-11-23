"""Routing entry points that connect risk estimates to path planning."""

from collections.abc import Sequence
from math import isfinite
from typing import Literal

from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.algorithms.whca_star import RollingHorizonPlan, plan_whca_window
from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models import Agent, Position, Warehouse


def plan_with_risk_map(
    warehouse: Warehouse,
    start: Position,
    goal: Position,
    risk_map: RiskMap,
    risk_weight: float = 5.0,
) -> list[Position] | None:
    """Plan a route using the current risk snapshot held by ``risk_map``.

    The caller is responsible for updating the map with observations before
    planning. The map must describe the same warehouse instance being routed.
    """
    if risk_map.warehouse is not warehouse:
        raise ValueError("risk_map must belong to the supplied warehouse")
    return risk_aware_astar(
        warehouse,
        start,
        goal,
        risk_at=risk_map.risk,
        risk_weight=risk_weight,
    )


def plan_rolling_window_with_risk_map(
    warehouse: Warehouse,
    agents: Sequence[Agent],
    risk_map: RiskMap,
    *,
    window_size: int,
    commit_steps: int,
    planner: Literal["whca_star", "ecbs", "ecbs_full_trip"] = "whca_star",
    ecbs_weight: float = 1.5,
    ecbs_max_high_level_nodes: int | None = None,
    priority_start: int = 0,
    risk_weight: float = 5.0,
) -> RollingHorizonPlan | None:
    """Plan one multi-agent rolling window using a complete RiskMap snapshot.

    The caller updates ``risk_map`` with the latest reports before each call,
    executes only the returned committed prefixes, then calls again from the
    observed positions. Risk is held constant within this planning call; a new
    call reads the latest RiskMap beliefs. A mapped RiskMap must cover every
    traversable cell so no cell silently falls back to an independent filter.
    Set ``risk_weight=0`` to use the same rolling planner without risk costs.
    """
    if risk_map.warehouse is not warehouse:
        raise ValueError("risk_map must belong to the supplied warehouse")
    if not isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    valid_cells = {
        (row, col)
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }
    if set(risk_map.cell_to_segment) != valid_cells:
        raise ValueError("risk_map must map every traversable warehouse cell")

    risk_at = (
        lambda position, _timestep: risk_map.risk(position)
    ) if risk_weight > 0 else None
    return plan_whca_window(
        warehouse,
        list(agents),
        window_size=window_size,
        commit_steps=commit_steps,
        priority_start=priority_start,
        planner=planner,
        ecbs_weight=ecbs_weight,
        ecbs_max_high_level_nodes=ecbs_max_high_level_nodes,
        risk_at=risk_at,
        risk_weight=risk_weight,
    )
