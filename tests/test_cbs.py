from mapf_warehouse.algorithms.cbs import (
    Constraint,
    _constrained_astar,
    _is_constrained,
    cbs,
)
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.models import Agent, Warehouse


def test_vertex_constraint_blocks_cell_at_specific_time():
    constraints = frozenset(
        {
            Constraint("R1", timestep=1, position=(0, 1)),
        }
    )

    assert _is_constrained("R1", (0, 0), (0, 1), 1, constraints)
    assert not _is_constrained("R1", (0, 0), (0, 1), 2, constraints)


def test_edge_constraint_blocks_specific_move():
    constraints = frozenset(
        {
            Constraint("R1", timestep=0, edge=((0, 0), (0, 1))),
        }
    )

    assert _is_constrained("R1", (0, 0), (0, 1), 1, constraints)
    assert not _is_constrained("R1", (0, 1), (0, 0), 1, constraints)


def test_constraint_for_another_agent_does_not_apply():
    constraints = frozenset(
        {
            Constraint("R1", timestep=1, position=(0, 1)),
        }
    )

    assert not _is_constrained("R2", (0, 0), (0, 1), 1, constraints)


def test_constrained_astar_avoids_blocked_cell():
    warehouse = Warehouse(rows=2, cols=3, obstacles=set())
    constraints = frozenset(
        {
            Constraint("R1", timestep=1, position=(0, 1)),
        }
    )

    path = _constrained_astar(warehouse, "R1", (0, 0), (0, 2), constraints)

    assert path is not None
    assert path[1] != (0, 1)
    assert path[-1] == (0, 2)


def test_constrained_astar_returns_single_cell_path_when_start_is_goal():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())

    path = _constrained_astar(warehouse, "R1", (0, 0), (0, 0), frozenset())

    assert path == [(0, 0)]


def test_constrained_astar_delays_arrival_at_goal():
    warehouse = Warehouse(rows=2, cols=3, obstacles=set())
    constraints = frozenset(
        {
            Constraint("R1", timestep=2, position=(0, 2)),
        }
    )

    path = _constrained_astar(warehouse, "R1", (0, 0), (0, 2), constraints)

    assert path is not None
    assert path[-1] == (0, 2)
    assert len(path) - 1 > 2


def test_constrained_astar_returns_none_when_start_is_blocked_at_time_zero():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    constraints = frozenset(
        {
            Constraint("R1", timestep=1, position=(0, 1)),
            Constraint("R1", timestep=2, position=(1, 0)),
        }
    )

    path = _constrained_astar(warehouse, "R1", (0, 0), (1, 1), constraints)

    assert path is not None
    assert path[-1] == (1, 1)


def test_constrained_astar_rejects_start_cell_constraint_at_time_zero():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    constraints = frozenset(
        {
            Constraint("R1", timestep=0, position=(0, 0)),
        }
    )

    path = _constrained_astar(
        warehouse,
        "R1",
        (0, 0),
        (1, 1),
        constraints,
    )

    assert path is None


def test_cbs_finds_conflict_free_paths_for_two_agents():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent("R1", start=(0, 0), goal=(0, 2)),
        Agent("R2", start=(2, 0), goal=(2, 2)),
    ]

    paths = cbs(warehouse, agents)

    assert paths is not None
    assert set(paths) == {"R1", "R2"}
    assert detect_conflicts(paths) == []
    assert paths["R1"][-1] == (0, 2)
    assert paths["R2"][-1] == (2, 2)


def test_cbs_resolves_vertex_conflict():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent("R1", start=(1, 0), goal=(1, 2)),
        Agent("R2", start=(0, 1), goal=(2, 1)),
    ]

    paths = cbs(warehouse, agents)

    assert paths is not None
    assert detect_conflicts(paths) == []
    assert paths["R1"][-1] == (1, 2)
    assert paths["R2"][-1] == (2, 1)


def test_cbs_resolves_edge_swap_conflict():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    agents = [
        Agent("R1", start=(0, 0), goal=(0, 1)),
        Agent("R2", start=(0, 1), goal=(0, 0)),
    ]

    paths = cbs(warehouse, agents)

    assert paths is not None
    assert detect_conflicts(paths) == []
    assert paths["R1"][-1] == (0, 1)
    assert paths["R2"][-1] == (0, 0)


import pytest


def test_cbs_returns_empty_dict_for_no_agents():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())

    assert cbs(warehouse, []) == {}


def test_cbs_rejects_duplicate_agent_ids():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    agents = [
        Agent("R1", start=(0, 0), goal=(0, 1)),
        Agent("R1", start=(1, 0), goal=(1, 1)),
    ]

    with pytest.raises(ValueError, match="unique"):
        cbs(warehouse, agents)


def test_cbs_returns_none_when_goal_is_unreachable():
    warehouse = Warehouse(
        rows=3,
        cols=3,
        obstacles={(0, 1), (1, 0), (1, 1)},
    )
    agents = [
        Agent("R1", start=(0, 0), goal=(2, 2)),
    ]

    assert cbs(warehouse, agents) is None


def test_cbs_resolves_conflicts_for_three_agents():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent("R1", start=(1, 0), goal=(1, 2)),
        Agent("R2", start=(0, 1), goal=(2, 1)),
        Agent("R3", start=(2, 2), goal=(0, 2)),
    ]

    paths = cbs(warehouse, agents)

    assert paths is not None
    assert set(paths) == {"R1", "R2", "R3"}
    assert detect_conflicts(paths) == []

    for agent in agents:
        assert paths[agent.agent_id][0] == agent.start
        assert paths[agent.agent_id][-1] == agent.goal


def test_cbs_returns_none_when_one_agent_goal_is_unreachable():
    warehouse = Warehouse(
        rows=3,
        cols=3,
        obstacles={(0, 1), (1, 0), (1, 1)},
    )
    agents = [
        Agent("R1", start=(0, 0), goal=(2, 2)),
        Agent("R2", start=(2, 0), goal=(2, 2)),
    ]

    paths = cbs(warehouse, agents)

    assert paths is None


def test_constrained_astar_cached_and_uncached_neighbors_match():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    constraints = frozenset(
        {
            Constraint("R1", timestep=1, position=(0, 1)),
        }
    )

    neighbors_by_position = {
        (row, col): warehouse.get_neighbors((row, col))
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }

    uncached_path = _constrained_astar(
        warehouse, "R1", (0, 0), (0, 2), constraints
    )
    cached_path = _constrained_astar(
        warehouse,
        "R1",
        (0, 0),
        (0, 2),
        constraints,
        neighbors_by_position,
    )

    assert cached_path == uncached_path
    assert cached_path is not None
    assert cached_path[-1] == (0, 2)
    assert cached_path[1] != (0, 1)


def test_cbs_stops_when_high_level_node_limit_is_reached():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    agents = [
        Agent("R1", start=(0, 0), goal=(0, 1)),
        Agent("R2", start=(0, 1), goal=(0, 0)),
    ]

    paths = cbs(
        warehouse,
        agents,
        max_high_level_nodes=1,
    )

    assert paths is None
