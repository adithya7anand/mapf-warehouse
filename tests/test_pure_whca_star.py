"""Tests for the pure WHCA* implementation (without CBS fallback)."""

import pytest

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse


def test_single_agent_reaches_goal():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [Agent(agent_id="A1", start=(0, 0), goal=(2, 2))]

    paths = pure_whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert paths["A1"][0] == (0, 0)
    assert paths["A1"][-1] == (2, 2)
    assert not detect_conflicts(paths)


def test_agent_avoids_obstacle():
    warehouse = Warehouse(rows=3, cols=3, obstacles={(0, 1)})
    agents = [Agent(agent_id="A1", start=(0, 0), goal=(0, 2))]

    paths = pure_whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert paths["A1"][0] == (0, 0)
    assert paths["A1"][-1] == (0, 2)
    assert (0, 1) not in paths["A1"]
    assert not detect_conflicts(paths)


def test_multiple_agents_have_conflict_free_paths():
    warehouse = Warehouse(rows=8, cols=8, obstacles=set())
    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(7, 7)),
        Agent(agent_id="R2", start=(7, 0), goal=(0, 7)),
    ]

    paths = pure_whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert set(paths) == {"R1", "R2"}
    assert paths["R1"][0] == (0, 0)
    assert paths["R1"][-1] == (7, 7)
    assert paths["R2"][0] == (7, 0)
    assert paths["R2"][-1] == (0, 7)
    assert not detect_conflicts(paths)


def test_agent_already_at_goal():
    warehouse = Warehouse(rows=4, cols=4, obstacles=set())
    agents = [Agent(agent_id="A1", start=(2, 2), goal=(2, 2))]

    paths = pure_whca_star(warehouse, agents, window_size=3)

    assert paths == {"A1": [(2, 2)]}
    assert not detect_conflicts(paths)


@pytest.mark.parametrize("window_size", [0, -1])
def test_invalid_window_size_raises_value_error(window_size):
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [Agent(agent_id="A1", start=(0, 0), goal=(2, 2))]

    with pytest.raises(ValueError, match="window_size must be positive"):
        pure_whca_star(warehouse, agents, window_size=window_size)


def test_empty_agent_list_returns_empty_paths():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())

    assert pure_whca_star(warehouse, [], window_size=5) == {}


def test_duplicate_agent_ids_raise_value_error():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(1, 1)),
        Agent(agent_id="A1", start=(4, 4), goal=(3, 3)),
    ]

    with pytest.raises(ValueError, match="Agent IDs must be unique"):
        pure_whca_star(warehouse, agents, window_size=5)


def test_duplicate_start_positions_return_none():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(1, 1)),
        Agent(agent_id="A2", start=(0, 0), goal=(4, 4)),
    ]

    assert pure_whca_star(warehouse, agents, window_size=5) is None

def test_storage_aisles_produces_conflict_free_paths():
    """Regression test for WHCA* failure in the storage-aisle benchmark."""
    rows, cols = 10, 12
    shelf_columns = (3, 6, 9)
    obstacles = {
            (row, col)
            for col in shelf_columns
            for row in range(1, 9)
            if row not in (4, 7)
        }
    warehouse = Warehouse(rows=rows, cols=cols, obstacles=obstacles)
    agents = [
            Agent("R1", (9, 0), (0, 11)),
            Agent("R2", (9, 2), (0, 8)),
            Agent("R3", (9, 4), (0, 5)),
            Agent("R4", (9, 7), (0, 2)),
            Agent("R5", (9, 11), (0, 0)),
            Agent("R6", (8, 1), (1, 10)),
        ]

    paths = pure_whca_star(warehouse, agents, window_size=10)

    assert paths is not None
    assert set(paths) == {agent.agent_id for agent in agents}
    assert not detect_conflicts(paths)

    for agent in agents:
        assert paths[agent.agent_id][0] == agent.start
        assert paths[agent.agent_id][-1] == agent.goal



def test_default_options_match_none_for_all_saved_stress_scenarios():
    import json
    from pathlib import Path

    from mapf_warehouse.algorithms.pure_whca_star import WhcaOptions

    source = Path(__file__).parents[1] / "examples" / (
        "mapf_whca_stress_scenarios.json"
    )
    data = json.loads(source.read_text(encoding="utf-8"))
    for case in data["scenarios"]:
        warehouse = Warehouse(
            case["rows"], case["cols"],
            {tuple(cell) for cell in case["obstacles"]},
        )
        agents = [
            Agent(item["agent_id"], tuple(item["start"]), tuple(item["goal"]))
            for item in case["agents"]
        ]
        original = pure_whca_star(warehouse, agents, window_size=10)
        configured = pure_whca_star(
            warehouse, agents, window_size=10, options=WhcaOptions()
        )
        assert configured == original, case["scenario"]


def test_stress_007_solves_at_windows_10_and_15():
    import json
    from pathlib import Path

    source = Path(__file__).parents[1] / "examples" / (
        "mapf_whca_stress_scenarios.json"
    )
    data = json.loads(source.read_text(encoding="utf-8"))
    case = next(
        item for item in data["scenarios"]
        if item["scenario"] == "stress_007"
    )
    warehouse = Warehouse(
        case["rows"], case["cols"],
        {tuple(cell) for cell in case["obstacles"]},
    )
    agents = [
        Agent(item["agent_id"], tuple(item["start"]), tuple(item["goal"]))
        for item in case["agents"]
    ]
    for window_size in (10, 15):
        paths = pure_whca_star(warehouse, agents, window_size=window_size)
        assert paths is not None
        assert not detect_conflicts(paths)


def test_optional_stats_are_populated_without_changing_solution():
    warehouse = Warehouse(5, 5, set())
    agents = [Agent("R1", (0, 0), (4, 4))]
    stats = {}
    plain = pure_whca_star(warehouse, agents, window_size=5)
    measured = pure_whca_star(
        warehouse, agents, window_size=5, stats=stats
    )
    assert measured == plain
    assert stats["windows_used"] >= 1
    assert stats["highest_escalation_level"] == 0
    assert stats["failure_reason"] == "success"

def test_risk_aware_planner_avoids_high_risk_cell():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    risky_cell = (1, 2)
    agents = [
        Agent(agent_id="A1", start=(1, 0), goal=(1, 4)),
        ]

    paths = pure_whca_star(
            warehouse,
            agents,
            window_size=8,
            risk_at=lambda pos: 1.0 if pos == risky_cell else 0.0,
            risk_weight=5.0,
        )

    assert paths is not None
    assert risky_cell not in paths["A1"]
    assert not detect_conflicts(paths)

def test_risk_aware_multi_agent_paths_remain_conflict_free():
    warehouse = Warehouse(rows=6, cols=6, obstacles=set())
    agents = [
            Agent(agent_id="A1", start=(0, 0), goal=(5, 5)),
            Agent(agent_id="A2", start=(5, 0), goal=(0, 5)),
        ]

    paths = pure_whca_star(
            warehouse,
            agents,
            window_size=4,
            risk_at=lambda pos: 0.8 if pos[0] == 2 else 0.0,
            risk_weight=2.0,
        )

    assert paths is not None
    assert set(paths) == {"A1", "A2"}
    assert not detect_conflicts(paths)

def test_risk_aware_planner_rejects_negative_weight():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
            Agent(agent_id="A1", start=(0, 0), goal=(2, 2)),
        ]

    with pytest.raises(ValueError, match="risk_weight"):
            pure_whca_star(
                warehouse,
                agents,
                risk_at=lambda pos: 0.0,
                risk_weight=-1.0,
            )

def test_risk_aware_planner_rejects_out_of_range_risk():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
            Agent(agent_id="A1", start=(0, 0), goal=(2, 2)),
        ]

    with pytest.raises(ValueError, match="Risk values"):
            pure_whca_star(
                warehouse,
                agents,
                risk_at=lambda pos: 1.5,
            )

