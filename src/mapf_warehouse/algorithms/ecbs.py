"""Enhanced Conflict-Based Search (ECBS) for warehouse MAPF.

This implementation uses high-level focal selection and constrained A* for
each individual agent. Finite-window low-level search is exact for the stated
objective. Full-trip search retains its finite time horizon; with arbitrary
time-varying risk that horizon can exclude cheaper later arrivals. This
variant does not implement low-level focal search.
"""

import heapq
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from math import isfinite

from mapf_warehouse.algorithms.cbs import (
    Constraint,
    _constrained_astar,
    _is_constrained_indexed,
)
from mapf_warehouse.algorithms.conflicts import Conflict, detect_conflicts
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.models import Agent, Position, Warehouse


@dataclass
class ECBSNode:
    """Candidate multi-agent solution explored by ECBS."""

    constraints: frozenset[Constraint]
    paths: dict[str, list[Position]]
    cost: float
    conflicts: list[Conflict] = field(default_factory=list)


def ecbs_window(
    warehouse: Warehouse,
    agents: list[Agent],
    *,
    window_size: int,
    weight: float = 1.5,
    max_high_level_nodes: int | None = None,
    risk_at: Callable[[Position, int], float] | None = None,
    risk_weight: float = 0.0,
    risk_wait_penalty: float = 0.0,
) -> dict[str, list[Position]] | None:
    """Resolve conflicts only at times 0..w; return w+1 positions per robot.

    Objective: summed window transition costs plus static BFS distance from
    each endpoint to its goal. A transition costs 1 + beta*risk(destination,t)
    plus the optional wait penalty. Staying at the goal costs zero. Goals
    may be vacated if constraints require it. Risk must be stable for each
    (position, time) during one call and is queried only at times 1..w.

    Exact low-level A* plus high-level focal selection bounds this objective
    by ``weight`` times its optimum when a solution is returned. This is not
    a bound on an executed lifelong mission, future risk, or full-trip SOC.
    Node caps can return None even when the window is feasible.
    """
    return ecbs(
        warehouse, agents, weight=weight,
        max_high_level_nodes=max_high_level_nodes,
        risk_at=risk_at, risk_weight=risk_weight, window_size=window_size,
        risk_wait_penalty=risk_wait_penalty,
    )


def _window_step_cost(
    current: Position, destination: Position, goal: Position, timestep: int,
    risk_at: Callable[[Position, int], float] | None,
    risk_weight: float, risk_wait_penalty: float,
) -> float:
    if current == destination == goal:
        return 0.0
    risk = risk_at(destination, timestep) if risk_at is not None else 0.0
    if not 0.0 <= risk <= 1.0:
        raise ValueError("Risk values must be between 0 and 1.")
    return 1.0 + risk_weight * risk + (
        risk_wait_penalty if destination == current else 0.0
    )


def _window_path_cost(
    path: list[Position], goal: Position, distances: dict[Position, int],
    risk_at: Callable[[Position, int], float] | None,
    risk_weight: float, risk_wait_penalty: float,
) -> float:
    return distances[path[-1]] + sum(
        _window_step_cost(path[t - 1], path[t], goal, t,
                          risk_at, risk_weight, risk_wait_penalty)
        for t in range(1, len(path))
    )


def _constrained_window_astar(
    agent: Agent, constraints: frozenset[Constraint],
    neighbors: dict[Position, list[Position]], distances: dict[Position, int],
    window_size: int, risk_at: Callable[[Position, int], float] | None,
    risk_weight: float, risk_wait_penalty: float,
) -> list[Position] | None:
    relevant = [c for c in constraints if c.agent_id == agent.agent_id]
    vertices = {(c.timestep, c.position) for c in relevant if c.position is not None}
    edges = {(c.timestep, *c.edge) for c in relevant if c.edge is not None}
    if (0, agent.start) in vertices:
        return None
    start = (agent.start, 0)
    costs = {start: 0.0}
    parents: dict[tuple[Position, int], tuple[Position, int] | None] = {start: None}
    frontier = [(float(distances[agent.start]), 0.0, 0, agent.start)]
    while frontier:
        _, cost, timestep, position = heapq.heappop(frontier)
        state = (position, timestep)
        if cost != costs[state]:
            continue
        if timestep == window_size:
            path = []
            cursor: tuple[Position, int] | None = state
            while cursor is not None:
                path.append(cursor[0])
                cursor = parents[cursor]
            return path[::-1]
        for destination in [position, *neighbors[position]]:
            next_time = timestep + 1
            if _is_constrained_indexed(position, destination, next_time, vertices, edges):
                continue
            next_cost = cost + _window_step_cost(
                position, destination, agent.goal, next_time,
                risk_at, risk_weight, risk_wait_penalty,
            )
            next_state = (destination, next_time)
            if next_cost >= costs.get(next_state, float("inf")):
                continue
            costs[next_state] = next_cost
            parents[next_state] = state
            heapq.heappush(frontier, (
                next_cost + distances[destination], next_cost, next_time, destination,
            ))
    return None


def ecbs(
    warehouse: Warehouse,
    agents: list[Agent],
    weight: float = 1.5,
    diagnostics: bool = False,
    max_high_level_nodes: int | None = None,
    risk_at: Callable[[Position, int], float] | None = None,
    risk_weight: float = 0.0,
    *,
    window_size: int | None = None,
    risk_wait_penalty: float = 0.0,
) -> dict[str, list[Position]] | None:
    """Find conflict-free paths using high-level focal selection.

    Nodes with cost <= weight * the minimum OPEN cost are eligible for FOCAL.
    Among eligible nodes, select the node with the fewest conflicts, then
    lowest cost. Window-mode constrained paths are optimal for the finite
    objective. Full-trip searches retain their finite time-horizon limits.

    Args:
        warehouse: Warehouse grid and obstacles.
        agents: Agents with unique IDs and starts; full trips need unique goals.
        weight: Suboptimality bound; must be >= 1.0.
        diagnostics: Print search statistics when a solution is found.
        max_high_level_nodes: Optional cap on expanded high-level nodes.
        risk_at: Optional time-indexed risk callback, called as
            ``risk_at(position, timestep)`` for each entered cell.
        risk_weight: Non-negative coefficient for the ``risk_at`` penalty.
        window_size: None solves full trips. An integer selects the finite
            window objective documented by ``ecbs_window``.
        risk_wait_penalty: Extra cost of non-goal waits in window mode only.

    Returns:
        Mapping from agent ID to path, or None if no solution is found before
        OPEN is exhausted or the configured node limit is reached.
    """
    if not isfinite(weight) or weight < 1.0:
        raise ValueError("weight must be >= 1.0.")
    if not isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be non-negative.")
    if risk_weight > 0 and risk_at is None:
        raise ValueError("risk_at is required when risk_weight is positive.")
    if max_high_level_nodes is not None and max_high_level_nodes < 1:
        raise ValueError("max_high_level_nodes must be at least 1 or None.")

    if window_size is not None and (
        isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1
    ):
        raise ValueError("window_size must be a positive integer")
    if not isfinite(risk_wait_penalty) or risk_wait_penalty < 0:
        raise ValueError("risk_wait_penalty must be finite and non-negative")
    if window_size is None and risk_wait_penalty:
        raise ValueError("risk_wait_penalty is supported only for windowed ECBS")

    started = time.perf_counter()

    if not agents:
        return {}

    agent_ids = [agent.agent_id for agent in agents]
    if len(agent_ids) != len(set(agent_ids)):
        raise ValueError("Agent IDs must be unique.")
    for agent in agents:
        agent.validate(warehouse)

    neighbors_by_position = {
        (row, col): warehouse.get_neighbors((row, col))
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }

    if len({a.start for a in agents}) != len(agents):
        return None
    if window_size is None and len({a.goal for a in agents}) != len(agents):
        return None
    distances_by_goal = {
        a.goal: distance_map(warehouse, a.goal, neighbors_by_position) for a in agents
    }
    if any(a.start not in distances_by_goal[a.goal] for a in agents):
        return None
    agents_by_id = {a.agent_id: a for a in agents}

    initial_constraints: frozenset[Constraint] = frozenset()
    initial_paths: dict[str, list[Position]] = {}
    low_level_calls = 0

    for agent in agents:
        low_level_calls += 1
        path = _constrained_path(
            warehouse, agent, initial_constraints, neighbors_by_position,
            risk_at, risk_weight, distances_by_goal[agent.goal],
            window_size, risk_wait_penalty,
        )
        if path is None:
            return None
        initial_paths[agent.agent_id] = path

    def make_node(
        constraints: frozenset[Constraint],
        paths: dict[str, list[Position]],
    ) -> ECBSNode:
        conflicts = detect_conflicts(paths)
        if window_size is not None:
            cost = sum(
                _window_path_cost(path, agents_by_id[aid].goal,
                                  distances_by_goal[agents_by_id[aid].goal],
                                  risk_at, risk_weight, risk_wait_penalty)
                for aid, path in paths.items()
            )
        elif risk_at is None or risk_weight == 0:
            cost = float(sum(len(path) - 1 for path in paths.values()))
        else:
            cost = sum(
                1.0 + risk_weight * risk_at(position, timestep)
                for path in paths.values()
                for timestep, position in enumerate(path[1:], start=1)
            )
        return ECBSNode(constraints, paths, cost, conflicts)

    serial = count()
    initial = make_node(initial_constraints, initial_paths)
    open_heap: list[tuple[float, int, ECBSNode]] = [
        (initial.cost, next(serial), initial)
    ]
    seen_constraints = {initial_constraints}
    expanded = 0

    while open_heap:
        if (
            max_high_level_nodes is not None
            and expanded >= max_high_level_nodes
        ):
            return None

        # The minimum-cost OPEN node defines the current focal bound.
        min_cost = open_heap[0][0]
        focal_bound = weight * min_cost

        eligible: list[tuple[float, int, ECBSNode]] = []
        while open_heap and open_heap[0][0] <= focal_bound:
            eligible.append(heapq.heappop(open_heap))

        # Prefer fewer conflicts; use cost and insertion order as tie-breakers.
        selected_index = min(
            range(len(eligible)),
            key=lambda i: (
                len(eligible[i][2].conflicts),
                eligible[i][0],
                eligible[i][1],
            ),
        )
        _, _, node = eligible.pop(selected_index)

        for item in eligible:
            heapq.heappush(open_heap, item)

        expanded += 1

        if not node.conflicts:
            if diagnostics:
                elapsed_ms = (time.perf_counter() - started) * 1000
                print(
                    "ECBS diagnostics (high-level focal variant):\n"
                    f"  Weight: {weight}\n"
                    f"  Total runtime: {elapsed_ms:.2f} ms\n"
                    f"  High-level nodes expanded: {expanded}\n"
                    f"  Low-level A* calls: {low_level_calls}\n"
                    f"  Solution cost: {node.cost}"
                )
            return node.paths

        conflict = min(
            node.conflicts,
            key=lambda item: (
                item.timestep,
                0 if item.conflict_type == "vertex" else 1,
            ),
        )

        for agent_id in (conflict.agent1, conflict.agent2):
            if conflict.conflict_type == "vertex":
                constraint = Constraint(
                    agent_id=agent_id,
                    timestep=conflict.timestep,
                    position=conflict.position,
                )
            elif conflict.conflict_type == "edge_swap":
                path = node.paths[agent_id]
                constraint = Constraint(
                    agent_id=agent_id,
                    timestep=conflict.timestep,
                    edge=(
                        path[conflict.timestep],
                        path[conflict.timestep + 1],
                    ),
                )
            else:
                raise ValueError(f"Unknown conflict type: {conflict.conflict_type}")

            new_constraints = node.constraints | {constraint}
            if new_constraints in seen_constraints:
                continue
            seen_constraints.add(new_constraints)

            agent = next(item for item in agents if item.agent_id == agent_id)
            low_level_calls += 1
            new_path = _constrained_path(
                warehouse, agent, new_constraints, neighbors_by_position,
                risk_at, risk_weight, distances_by_goal[agent.goal],
                window_size, risk_wait_penalty,
            )
            if new_path is None:
                continue

            new_paths = dict(node.paths)
            new_paths[agent_id] = new_path
            child = make_node(new_constraints, new_paths)
            heapq.heappush(
                open_heap,
                (child.cost, next(serial), child),
            )

    return None


def _constrained_path(
    warehouse: Warehouse,
    agent: Agent,
    constraints: frozenset[Constraint],
    neighbors_by_position: dict[Position, list[Position]],
    risk_at: Callable[[Position, int], float] | None,
    risk_weight: float,
    distances: dict[Position, int],
    window_size: int | None,
    risk_wait_penalty: float,
) -> list[Position] | None:
    """Dispatch to standard or time-varying-risk constrained A*."""
    if window_size is not None:
        return _constrained_window_astar(
            agent, constraints, neighbors_by_position, distances, window_size,
            risk_at, risk_weight, risk_wait_penalty,
        )
    if risk_at is None or risk_weight == 0:
        return _constrained_astar(
            warehouse, agent.agent_id, agent.start, agent.goal,
            constraints, neighbors_by_position, distances,
        )
    return _constrained_risk_astar(
        warehouse, agent, constraints, neighbors_by_position,
        risk_at, risk_weight, distances,
    )


def _constrained_risk_astar(
    warehouse: Warehouse,
    agent: Agent,
    constraints: frozenset[Constraint],
    neighbors_by_position: dict[Position, list[Position]],
    risk_at: Callable[[Position, int], float],
    risk_weight: float,
    distances: dict[Position, int],
) -> list[Position] | None:
    """Find a minimum ``1 + beta*risk(position, time)`` constrained path."""
    agent_constraints = [c for c in constraints if c.agent_id == agent.agent_id]
    if any(c.timestep == 0 and c.position == agent.start for c in agent_constraints):
        return None
    vertex_constraints = {
        (c.timestep, c.position) for c in agent_constraints if c.position is not None
    }
    edge_constraints = {
        (c.timestep, c.edge[0], c.edge[1])
        for c in agent_constraints if c.edge is not None
    }
    latest_constraint_time = max((c.timestep for c in constraints), default=0)
    horizon = warehouse.rows * warehouse.cols + latest_constraint_time + 1
    start_state = (agent.start, 0)
    frontier = [(float(distances[agent.start]), 0.0, 0, agent.start)]
    costs = {start_state: 0.0}
    came_from: dict[
        tuple[Position, int], tuple[Position, int] | None
    ] = {start_state: None}

    while frontier:
        _, current_cost, timestep, current = heapq.heappop(frontier)
        state = (current, timestep)
        if current_cost > costs.get(state, float("inf")):
            continue
        future_goal_constraint = any(
            (c.position == agent.goal and c.timestep > timestep)
            or (c.edge == (agent.goal, agent.goal) and c.timestep >= timestep)
            for c in agent_constraints
        )
        if current == agent.goal and not future_goal_constraint:
            path: list[Position] = []
            cursor: tuple[Position, int] | None = state
            while cursor is not None:
                path.append(cursor[0])
                cursor = came_from[cursor]
            return list(reversed(path))
        if timestep >= horizon:
            continue
        next_time = timestep + 1
        for neighbor in [current, *neighbors_by_position[current]]:
            if _is_constrained_indexed(
                current, neighbor, next_time, vertex_constraints, edge_constraints
            ):
                continue
            risk = risk_at(neighbor, next_time)
            if not 0.0 <= risk <= 1.0:
                raise ValueError("Risk values must be between 0 and 1.")
            next_cost = current_cost + 1.0 + risk_weight * risk
            next_state = (neighbor, next_time)
            if next_cost >= costs.get(next_state, float("inf")):
                continue
            costs[next_state] = next_cost
            came_from[next_state] = state
            heuristic = distances[neighbor]
            heapq.heappush(
                frontier, (next_cost + heuristic, next_cost, next_time, neighbor)
            )
    return None
