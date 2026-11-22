
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.models import Agent, Warehouse


def test_returns_empty_result_for_no_agents():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    assert pbs(warehouse, []) == {}


def test_rejects_duplicate_agent_ids():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    agents = [
        Agent("R1", (0, 0), (0, 1)),
        Agent("R1", (2, 0), (2, 1)),
    ]

    try:
        pbs(warehouse, agents)
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("Expected ValueError for duplicate agent IDs")


def test_plans_conflict_free_paths_for_separated_agents():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    agents = [
        Agent("R1", (0, 0), (0, 4)),
        Agent("R2", (2, 0), (2, 4)),
    ]

    paths = pbs(warehouse, agents)

    assert paths is not None
    assert paths["R1"][0] == agents[0].start
    assert paths["R1"][-1] == agents[0].goal
    assert paths["R2"][0] == agents[1].start
    assert paths["R2"][-1] == agents[1].goal
    assert detect_conflicts(paths) == []


def test_resolves_conflict_by_replanning_agents():
    warehouse = Warehouse(rows=2, cols=3, obstacles=set())
    agents = [
        Agent("R1", (0, 0), (0, 2)),
        Agent("R2", (0, 2), (0, 0)),
    ]

    paths = pbs(warehouse, agents)

    assert paths is not None
    assert paths["R1"][0] == agents[0].start
    assert paths["R1"][-1] == agents[0].goal
    assert paths["R2"][0] == agents[1].start
    assert paths["R2"][-1] == agents[1].goal
    assert detect_conflicts(paths) == []


def test_returns_none_when_goal_is_unreachable():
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

    assert pbs(warehouse, agents) is None

def test_plans_conflict_free_paths_for_three_agents():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    agents = [
        Agent("R1", (1, 0), (1, 4)),
        Agent("R2", (1, 4), (1, 0)),
        Agent("R3", (0, 2), (2, 2)),
    ]

    paths = pbs(warehouse, agents)

    assert paths is not None
    assert set(paths) == {"R1", "R2", "R3"}
    assert paths["R1"][0] == agents[0].start
    assert paths["R1"][-1] == agents[0].goal
    assert paths["R2"][0] == agents[1].start
    assert paths["R2"][-1] == agents[1].goal
    assert paths["R3"][0] == agents[2].start
    assert paths["R3"][-1] == agents[2].goal
    assert detect_conflicts(paths) == []
