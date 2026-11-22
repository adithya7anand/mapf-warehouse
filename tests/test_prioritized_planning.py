from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.prioritized_planning import (
    prioritized_planning,
)
from mapf_warehouse.models import Agent, Warehouse


def test_plans_paths_for_multiple_agents():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    agents = [
        Agent("R1", (0, 0), (0, 4)),
        Agent("R2", (2, 0), (2, 4)),
    ]

    paths = prioritized_planning(warehouse, agents)

    assert paths is not None
    assert paths["R1"][0] == agents[0].start
    assert paths["R1"][-1] == agents[0].goal
    assert paths["R2"][0] == agents[1].start
    assert paths["R2"][-1] == agents[1].goal
    assert detect_conflicts(paths) == []


def test_returns_empty_result_for_no_agents():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    assert prioritized_planning(warehouse, []) == {}


def test_rejects_duplicate_agent_ids():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent("R1", (0, 0), (0, 1)),
        Agent("R1", (2, 0), (2, 1)),
    ]

    try:
        prioritized_planning(warehouse, agents)
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("Expected ValueError for duplicate agent IDs")


def test_robot_does_not_enter_another_robots_goal():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    agents = [
        Agent("R1", (1, 1), (1, 2)),
        Agent("R2", (1, 0), (1, 4)),
    ]

    paths = prioritized_planning(warehouse, agents)

    assert paths is not None
    assert paths["R1"][-1] == (1, 2)
    assert paths["R2"][-1] == (1, 4)
    assert detect_conflicts(paths) == []


def test_opposite_direction_agents_avoid_conflicts_in_corridor():
    warehouse = Warehouse(
        rows=3,
        cols=5,
        obstacles={
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (2, 4),
        },
    )
    agents = [
        Agent("R1", (1, 0), (1, 4)),
        Agent("R2", (1, 4), (1, 0)),
    ]

    paths = prioritized_planning(warehouse, agents)

    if paths is not None:
        assert detect_conflicts(paths) == []


def test_planner_can_wait_to_avoid_a_reserved_cell():
    warehouse = Warehouse(rows=2, cols=3, obstacles=set())
    agents = [
        Agent("R1", (0, 1), (1, 1)),
        Agent("R2", (0, 0), (0, 2)),
    ]

    paths = prioritized_planning(warehouse, agents)

    assert paths is not None
    assert detect_conflicts(paths) == []


def test_planner_returns_none_when_goal_is_unreachable():
    warehouse = Warehouse(
        rows=3,
        cols=3,
        obstacles={
            (0, 1),
            (1, 0),
            (1, 2),
            (2, 1),
        },
    )
    agents = [Agent("R1", (1, 1), (0, 0))]

    paths = prioritized_planning(warehouse, agents)

    assert paths is None
