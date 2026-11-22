"""Integration tests for the warehouse congestion pipeline."""

import pytest

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.integration import (
    RiskMap,
    plan_rolling_window_with_risk_map,
    plan_with_risk_map,
)
from mapf_warehouse.models import Agent, Warehouse
from mapf_warehouse.simulation import CongestionGenerator, SimulationEnvironment


def test_public_component_imports():
    assert RiskMap is not None
    assert plan_rolling_window_with_risk_map is not None
    assert plan_with_risk_map is not None
    assert CongestionGenerator is not None
    assert SimulationEnvironment is not None


def test_simulation_risk_snapshot_matches_risk_map():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    environment = SimulationEnvironment(warehouse, seed=5)

    snapshot = environment.step()

    assert snapshot == environment.risk_map.snapshot()
    assert set(snapshot) == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_environment_risk_map_routes_around_reported_congestion():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    environment = SimulationEnvironment(warehouse, seed=5)
    for _ in range(10):
        environment.risk_map.update((1, 2), "STUCK")

    path = plan_with_risk_map(
        warehouse, (1, 0), (1, 4), environment.risk_map, risk_weight=30.0
    )

    assert path is not None
    assert (1, 2) not in path
    assert path[0] == (1, 0)
    assert path[-1] == (1, 4)
    assert all(warehouse.is_valid(position) for position in path)


def test_risk_map_from_another_warehouse_is_rejected():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    other_warehouse = Warehouse(rows=2, cols=2, obstacles=set())

    with pytest.raises(ValueError, match="belong to the supplied warehouse"):
        plan_with_risk_map(
            warehouse, (0, 0), (1, 1), RiskMap(other_warehouse)
        )


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_segment_risk_map_integrates_with_conflict_free_rolling_planning(planner):
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    mapping = {
        (row, col): f"row-{row}"
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
    }
    risk_map = RiskMap(warehouse, cell_to_segment=mapping)
    for _ in range(10):
        risk_map.update((1, 0), "STUCK")
    agents = [Agent("A", (1, 0), (1, 4)), Agent("B", (2, 4), (2, 0))]

    plan = plan_rolling_window_with_risk_map(
        warehouse,
        agents,
        risk_map,
        window_size=7,
        commit_steps=3,
        planner=planner,
        ecbs_max_high_level_nodes=500,
        risk_weight=20.0,
    )

    assert plan is not None
    assert plan.window_paths["A"][1] != (1, 1)
    assert detect_conflicts(plan.window_paths) == []
    assert all(len(path) == 8 for path in plan.window_paths.values())
    assert all(len(path) == 4 for path in plan.committed_paths.values())


def test_rolling_risk_map_controller_supports_no_risk_mode():
    warehouse = Warehouse(rows=3, cols=4, obstacles=set())
    risk_map = RiskMap(warehouse)
    agents = [Agent("A", (1, 0), (1, 3))]

    plan = plan_rolling_window_with_risk_map(
        warehouse,
        agents,
        risk_map,
        window_size=3,
        commit_steps=2,
        risk_weight=0.0,
    )

    assert plan is not None
    assert plan.committed_paths["A"][0] == agents[0].start
    assert plan.committed_paths["A"][-1] == (1, 2)


def test_rolling_risk_map_controller_rejects_partial_segment_mapping():
    warehouse = Warehouse(rows=2, cols=2, obstacles={(1, 1)})
    risk_map = RiskMap(warehouse, cell_to_segment={(0, 0): "only-one"})

    with pytest.raises(ValueError, match="every traversable warehouse cell"):
        plan_rolling_window_with_risk_map(
            warehouse,
            [Agent("A", (0, 0), (0, 1))],
            risk_map,
            window_size=2,
            commit_steps=1,
        )
