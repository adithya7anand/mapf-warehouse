import pytest

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.models import Agent, Warehouse


def make_crossing_scenario():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent(agent_id="R1", start=(1, 0), goal=(1, 2)),
        Agent(agent_id="R2", start=(1, 2), goal=(1, 0)),
    ]
    return warehouse, agents


def path_cost(paths):
    return sum(len(path) - 1 for path in paths.values())


def test_ecbs_returns_conflict_free_paths():
    warehouse, agents = make_crossing_scenario()

    paths = ecbs(warehouse, agents)

    assert paths is not None
    assert set(paths) == {"R1", "R2"}
    assert detect_conflicts(paths) == []


def test_ecbs_empty_agent_list_returns_empty_mapping():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    assert ecbs(warehouse, []) == {}


def test_ecbs_rejects_weight_below_one():
    warehouse, agents = make_crossing_scenario()

    with pytest.raises(ValueError, match="weight must be >= 1.0"):
        ecbs(warehouse, agents, weight=0.5)


def test_ecbs_rejects_zero_node_limit():
    warehouse, agents = make_crossing_scenario()

    with pytest.raises(ValueError, match="max_high_level_nodes"):
        ecbs(warehouse, agents, max_high_level_nodes=0)


def test_ecbs_returns_none_when_high_level_node_limit_is_reached():
    warehouse, agents = make_crossing_scenario()

    result = ecbs(warehouse, agents, max_high_level_nodes=1)

    assert result is None


def test_ecbs_cost_respects_weight_bound_against_cbs():
    warehouse, agents = make_crossing_scenario()

    optimal_paths = cbs(warehouse, agents)
    ecbs_paths = ecbs(warehouse, agents, weight=1.5)

    assert optimal_paths is not None
    assert ecbs_paths is not None
    assert detect_conflicts(ecbs_paths) == []
    assert path_cost(ecbs_paths) <= 1.5 * path_cost(optimal_paths)
