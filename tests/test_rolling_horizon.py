import pytest

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.models import Agent, Warehouse


def test_window_returns_conflict_free_horizon_and_commit_prefix():
    warehouse = Warehouse(rows=6, cols=6, obstacles=set())
    agents = [
        Agent("A", (0, 0), (0, 4)),
        Agent("B", (5, 5), (5, 1)),
    ]

    plan = plan_whca_window(
        warehouse, agents, window_size=4, commit_steps=2
    )

    assert plan is not None
    assert all(len(path) == 5 for path in plan.window_paths.values())
    assert all(len(path) == 3 for path in plan.committed_paths.values())
    assert detect_conflicts(plan.window_paths) == []
    assert all(
        plan.committed_paths[agent_id] == path[:3]
        for agent_id, path in plan.window_paths.items()
    )


def test_replanning_uses_observed_positions_and_updated_goals():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    first = plan_whca_window(
        warehouse,
        [Agent("A", (0, 0), (2, 0))],
        window_size=2,
        commit_steps=1,
    )
    assert first is not None
    observed = first.committed_paths["A"][-1]

    # A goal update can trigger another call before the regular h-step cadence.
    second = plan_whca_window(
        warehouse,
        [Agent("A", observed, (observed[0], observed[1] + 2))],
        window_size=2,
        commit_steps=1,
    )

    assert second is not None
    path = second.window_paths["A"]
    assert path[0] == observed
    assert path[-1] == (observed[0], observed[1] + 2)


def test_committed_prefixes_remain_conflict_free_across_replanning_boundary():
    warehouse = Warehouse(rows=5, cols=8, obstacles=set())
    agents = [Agent("A", (0, 0), (0, 7)), Agent("B", (4, 7), (4, 0))]
    first = plan_whca_window(
        warehouse, agents, window_size=4, commit_steps=2
    )
    assert first is not None

    next_agents = [
        Agent(agent.agent_id, first.committed_paths[agent.agent_id][-1], agent.goal)
        for agent in agents
    ]
    second = plan_whca_window(
        warehouse, next_agents, window_size=4, commit_steps=2,
        priority_start=first.priority_start + 1,
    )
    assert second is not None

    combined = {
        agent.agent_id: first.committed_paths[agent.agent_id]
        + second.committed_paths[agent.agent_id][1:]
        for agent in agents
    }
    assert detect_conflicts(combined) == []


def test_invalid_commit_length_raises_error():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    with pytest.raises(ValueError, match="commit_steps"):
        plan_whca_window(
            warehouse, [Agent("A", (0, 0), (1, 1))],
            window_size=2, commit_steps=3,
        )


def test_empty_rolling_window_plan():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    plan = plan_whca_window(
        warehouse, [], window_size=3, commit_steps=1
    )
    assert plan is not None
    assert plan.window_paths == {}
    assert plan.committed_paths == {}


def test_ecbs_backend_returns_conflict_free_window_prefix():
    warehouse = Warehouse(rows=6, cols=6, obstacles=set())
    agents = [
        Agent("A", (0, 0), (0, 5)),
        Agent("B", (5, 5), (5, 0)),
    ]

    plan = plan_whca_window(
        warehouse,
        agents,
        window_size=3,
        commit_steps=2,
        planner="ecbs",
        ecbs_weight=1.5,
        ecbs_max_high_level_nodes=500,
    )

    assert plan is not None
    assert all(len(path) == 4 for path in plan.window_paths.values())
    assert all(len(path) == 3 for path in plan.committed_paths.values())
    assert detect_conflicts(plan.window_paths) == []


def test_unknown_window_planner_is_rejected():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    with pytest.raises(ValueError, match="planner must be"):
        plan_whca_window(
            warehouse,
            [Agent("A", (0, 0), (1, 1))],
            window_size=2,
            commit_steps=1,
            planner="other",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_time_varying_risk_changes_window_route(planner):
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    agent = Agent("A", (1, 0), (1, 4))

    def risk_at(position, timestep):
        return 1.0 if position == (1, 2) and timestep == 2 else 0.0

    plan = plan_whca_window(
        warehouse,
        [agent],
        window_size=5,
        commit_steps=2,
        planner=planner,
        risk_at=risk_at,
        risk_weight=5.0,
    )

    assert plan is not None
    assert plan.window_paths["A"][2] != (1, 2)
    assert detect_conflicts(plan.window_paths) == []


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_static_risk_wait_penalty_prevents_repeated_waiting(planner):
    warehouse = Warehouse(rows=1, cols=3, obstacles=set())
    plan = plan_whca_window(
        warehouse,
        [Agent("A", (0, 0), (0, 2))],
        window_size=2,
        commit_steps=1,
        risk_at=lambda position, _time: 1.0 if position == (0, 1) else 0.0,
        risk_weight=5.0,
        risk_wait_penalty=6.0,
        planner=planner,
    )

    assert plan is not None
    assert plan.committed_paths["A"] == [(0, 0), (0, 1)]


def test_invalid_risk_value_is_rejected():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())
    with pytest.raises(ValueError, match="Risk values"):
        plan_whca_window(
            warehouse,
            [Agent("A", (0, 0), (0, 2))],
            window_size=2,
            commit_steps=1,
            risk_at=lambda _position, _timestep: 1.5,
            risk_weight=2.0,
        )
