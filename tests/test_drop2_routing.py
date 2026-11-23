"""Regression cases and independent finite-window objective checks."""

import random
from collections import deque
from itertools import product
from pathlib import Path

import pytest

from mapf_warehouse.algorithms.cbs import Constraint, _constrained_astar
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.algorithms.ecbs import ecbs_window
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.benchmarks.movingai import (
    connected_components,
    load_map,
    load_scenarios,
)
from mapf_warehouse.models import Agent, Warehouse

ROOT = Path(__file__).resolve().parents[1]


def test_ca_cannot_park_before_a_reserved_future_goal_visit():
    warehouse = Warehouse(2, 5, set())
    agents = [Agent("first", (0, 0), (0, 4)), Agent("later", (1, 2), (0, 2))]
    paths = prioritized_planning(warehouse, agents)
    assert paths is not None
    assert paths["later"][-1] == (0, 2)
    assert len(paths["later"]) - 1 > 2
    assert detect_conflicts(paths) == []


def test_ca_robot_already_at_goal_must_yield_to_future_reservation():
    warehouse = Warehouse(2, 5, set())
    agents = [Agent("first", (0, 0), (0, 4)), Agent("parked", (0, 2), (0, 2))]
    paths = prioritized_planning(warehouse, agents)
    assert paths is not None
    assert len(paths["parked"]) > 1
    assert detect_conflicts(paths) == []


def test_whca_checks_goal_occupancy_for_the_rest_of_the_window():
    plan = plan_whca_window(
        Warehouse(2, 5, set()),
        [Agent("first", (0, 0), (0, 4)), Agent("later", (1, 2), (0, 2))],
        window_size=4, commit_steps=1,
    )
    assert plan is not None and plan.priority_start == 0
    assert detect_conflicts(plan.window_paths) == []


def test_ca_duplicate_starts_and_goals_return_no_invalid_solution():
    warehouse = Warehouse(2, 3, set())
    assert prioritized_planning(warehouse, [
        Agent("a", (0, 0), (0, 2)), Agent("b", (0, 0), (1, 2)),
    ]) is None
    assert prioritized_planning(warehouse, [
        Agent("a", (0, 0), (0, 2)), Agent("b", (1, 0), (0, 2)),
    ]) is None


@pytest.mark.parametrize("map_suffix,scenario,fleet", [
    (1, 6, 4), (1, 7, 4), (1, 3, 8), (1, 6, 8), (1, 7, 8),
    (1, 3, 12), (1, 6, 12), (1, 7, 12), (2, 9, 12), (1, 14, 2),
])
def test_ca_historical_invalid_proposal_map_cases(map_suffix, scenario, fleet):
    """First valid scenario rows, as selected by the historical D5 runner."""
    name = f"warehouse-10-20-10-2-{map_suffix}"
    warehouse = load_map(ROOT / f"data/movingai/{name}.map")
    rows = load_scenarios(ROOT / f"data/movingai/{name}-random-{scenario}.scen")
    connected = {
        cell: index for index, cells in enumerate(connected_components(warehouse))
        for cell in cells
    }
    valid = [row for row in rows
             if row["start"] in connected and row["goal"] in connected
             and connected[row["start"]] == connected[row["goal"]]]
    agents = [Agent(f"R{index + 1}", row["start"], row["goal"])
              for index, row in enumerate(valid[:fleet])]
    assert len(agents) == fleet
    paths = prioritized_planning(warehouse, agents)
    # A priority order may be incomplete, but may never report a colliding solution.
    if paths is not None:
        assert detect_conflicts(paths) == []
        for agent in agents:
            assert paths[agent.agent_id][0] == agent.start
            assert paths[agent.agent_id][-1] == agent.goal


def test_shared_bfs_accounts_for_obstacles_and_unreachable_cells():
    warehouse = Warehouse(3, 3, {(0, 1), (1, 1)})
    assert distance_map(warehouse, (0, 2))[(0, 0)] == 6
    warehouse.obstacles.add((2, 1))
    assert (0, 0) not in distance_map(warehouse, (0, 2))
    assert _constrained_astar(warehouse, "a", (0, 0), (0, 2), frozenset()) is None


def test_cbs_respects_a_future_forbidden_goal_wait():
    warehouse = Warehouse(2, 2, set())
    path = _constrained_astar(warehouse, "a", (0, 0), (0, 0), frozenset({
        Constraint("a", 1, edge=((0, 0), (0, 0))),
    }))
    assert path is not None
    assert len(path) >= 3
    assert (path[1], path[2]) != ((0, 0), (0, 0))


def _reference_distances(warehouse, goal):
    distances, frontier = {goal: 0}, deque([goal])
    while frontier:
        position = frontier.popleft()
        for neighbor in warehouse.get_neighbors(position):
            if neighbor not in distances:
                distances[neighbor] = distances[position] + 1
                frontier.append(neighbor)
    return distances


def _step_cost(source, target, goal, tick, beta, wait_penalty):
    if source == target == goal:
        return 0.0
    risk = float(target == (0, 1) and tick % 2 == 0)
    return 1 + beta * risk + (wait_penalty if source == target else 0)


def _joint_optimum(warehouse, agents, horizon, beta, wait_penalty):
    """Exhaustive joint-state DP: no CBS constraints, focal queues, or path helper."""
    costs = {tuple(a.start for a in agents): 0.0}
    for tick in range(1, horizon + 1):
        following = {}
        for origins, cost in costs.items():
            choices = [[p, *warehouse.get_neighbors(p)] for p in origins]
            for targets in product(*choices):
                if len(set(targets)) != len(targets):
                    continue
                if any(origins[i] == targets[j] and origins[j] == targets[i]
                       for i in range(len(agents)) for j in range(i + 1, len(agents))):
                    continue
                value = cost + sum(_step_cost(s, d, a.goal, tick, beta, wait_penalty)
                                   for s, d, a in zip(origins, targets, agents, strict=True))
                following[targets] = min(value, following.get(targets, float("inf")))
        costs = following
    distances = [_reference_distances(warehouse, a.goal) for a in agents]
    return min(cost + sum(d[p] for d, p in zip(distances, positions, strict=True))
               for positions, cost in costs.items())


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("weight", [1.0, 1.2, 1.5])
@pytest.mark.parametrize("beta,wait_penalty", [(0.0, 0.0), (2.0, 1.0)])
def test_window_ecbs_bound_against_exhaustive_joint_solver(horizon, weight, beta, wait_penalty):
    rng = random.Random(5100)
    for obstacles in [set(), {(1, 1)}]:
        warehouse = Warehouse(2, 3, obstacles)
        cells = [(r, c) for r in range(2) for c in range(3) if (r, c) not in obstacles]
        for _ in range(3):
            starts = rng.sample(cells, 2)
            goals = rng.sample(cells, 2)
            agents = [Agent(str(i), starts[i], goals[i]) for i in range(2)]
            paths = ecbs_window(
                warehouse, agents, window_size=horizon, weight=weight,
                risk_at=lambda p, t: float(p == (0, 1) and t % 2 == 0),
                risk_weight=beta, risk_wait_penalty=wait_penalty,
            )
            assert paths is not None
            assert detect_conflicts(paths) == []
            actual = 0.0
            for agent in agents:
                path = paths[agent.agent_id]
                assert len(path) == horizon + 1 and path[0] == agent.start
                actual += _reference_distances(warehouse, agent.goal)[path[-1]]
                for tick in range(1, horizon + 1):
                    assert path[tick] in [path[tick - 1], *warehouse.get_neighbors(path[tick - 1])]
                    actual += _step_cost(path[tick - 1], path[tick], agent.goal,
                                         tick, beta, wait_penalty)
            optimum = _joint_optimum(warehouse, agents, horizon, beta, wait_penalty)
            assert optimum - 1e-9 <= actual <= weight * optimum + 1e-9


def test_window_does_not_resolve_future_conflicts_or_query_future_risk():
    # Swapping ends of this corridor is impossible for complete paths, but
    # both robots can safely approach within the one-step window.
    warehouse = Warehouse(1, 5, set())
    agents = [Agent("a", (0, 0), (0, 4)), Agent("b", (0, 4), (0, 0))]

    def risk(_position, tick):
        assert 1 <= tick <= 1
        return 0.1

    plan = plan_whca_window(warehouse, agents, window_size=1, commit_steps=1,
                            planner="ecbs", risk_at=risk, risk_weight=2)
    assert plan is not None
    assert plan.window_paths == {"a": [(0, 0), (0, 1)], "b": [(0, 4), (0, 3)]}
    assert detect_conflicts(plan.window_paths) == []


def test_legacy_full_trip_backend_remains_explicitly_available():
    warehouse = Warehouse(2, 5, set())
    plan = plan_whca_window(warehouse, [Agent("a", (0, 0), (0, 4))],
                            window_size=2, commit_steps=1, planner="ecbs_full_trip")
    assert plan is not None
    assert plan.committed_paths["a"] == [(0, 0), (0, 1)]


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), 0.9])
def test_window_rejects_nonfinite_or_invalid_bounds(weight):
    with pytest.raises(ValueError, match="weight"):
        ecbs_window(Warehouse(2, 2, set()), [], window_size=2, weight=weight)


def test_window_high_level_cap_is_not_reported_as_a_solution():
    agents = [Agent("a", (0, 0), (0, 2)), Agent("b", (0, 2), (0, 0))]
    assert ecbs_window(Warehouse(2, 3, set()), agents, window_size=2,
                       max_high_level_nodes=1) is None
