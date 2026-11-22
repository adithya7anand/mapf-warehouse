import pytest

"""Tests for the WHCA* pathfinding algorithm."""

from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.models import Agent, Warehouse


def test_single_agent_reaches_goal():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(2, 2)),
    ]

    paths = whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert paths["A1"][0] == (0, 0)
    assert paths["A1"][-1] == (2, 2)


def test_agent_avoids_obstacle():
    warehouse = Warehouse(
        rows=3,
        cols=3,
        obstacles={(0, 1)},
    )
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(0, 2)),
    ]

    paths = whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert paths["A1"][0] == (0, 0)
    assert paths["A1"][-1] == (0, 2)
    assert (0, 1) not in paths["A1"]


def test_agents_have_conflict_free_paths():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(0, 4)),
        Agent(agent_id="A2", start=(4, 4), goal=(4, 0)),
    ]

    paths = whca_star(warehouse, agents, window_size=5)

    assert paths is not None
    assert paths["A1"][-1] == (0, 4)
    assert paths["A2"][-1] == (4, 0)


def test_invalid_window_size_raises_error():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agents = [
        Agent(agent_id="A1", start=(0, 0), goal=(2, 2)),
    ]

    with pytest.raises(ValueError, match="window_size must be positive"):
        whca_star(warehouse, agents, window_size=0)


def test_empty_agent_list_returns_empty_paths():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())

    assert whca_star(warehouse, [], window_size=5) == {}
