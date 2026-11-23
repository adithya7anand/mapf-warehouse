
import heapq
import time
from dataclasses import dataclass, field
from itertools import count

from mapf_warehouse.algorithms.conflicts import (
    Conflict,
    detect_conflicts,
)
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.models import Agent, Position, Warehouse


@dataclass(frozen=True)
class Constraint:
    """A restriction on a robot's position or movement at a time step."""

    agent_id: str
    timestep: int
    position: Position | None = None
    edge: tuple[Position, Position] | None = None


@dataclass
class CBSNode:
    """A candidate multi-robot solution explored by CBS."""

    constraints: frozenset[Constraint]
    paths: dict[str, list[Position]]
    cost: int
    conflicts: list[Conflict] = field(default_factory=list)


def _is_constrained(
    agent_id: str,
    current: Position,
    next_position: Position,
    next_timestep: int,
    constraints: frozenset[Constraint] | list[Constraint],
) -> bool:
    """Check whether a move violates the agent's constraints.

    This helper keeps the original signature for compatibility with tests
    and any other code that calls it directly.
    """
    for constraint in constraints:
        if constraint.agent_id != agent_id:
            continue

        if (
            constraint.timestep == next_timestep
            and constraint.position == next_position
        ):
            return True

        if (
            constraint.timestep == next_timestep - 1
            and constraint.edge == (current, next_position)
        ):
            return True

    return False


def _is_constrained_indexed(
    current: Position,
    next_position: Position,
    next_timestep: int,
    vertex_constraints: set[tuple[int, Position]],
    edge_constraints: set[tuple[int, Position, Position]],
) -> bool:
    """Check constraints using prebuilt sets for fast lookups."""
    if (next_timestep, next_position) in vertex_constraints:
        return True

    return (
        next_timestep - 1,
        current,
        next_position,
    ) in edge_constraints


def _constrained_astar(
    warehouse: Warehouse,
    agent_id: str,
    start: Position,
    goal: Position,
    constraints: frozenset[Constraint],
    neighbors_by_position: dict[Position, list[Position]] | None = None,
    distances: dict[Position, int] | None = None,
) -> list[Position] | None:
    """Find a shortest path that respects space-time constraints."""
    if distances is None:
        distances = distance_map(warehouse, goal, neighbors_by_position)
    if start not in distances:
        return None
    agent_constraints = [
        constraint
        for constraint in constraints
        if constraint.agent_id == agent_id
    ]

    # Reject the path if the starting position is forbidden at time zero.
    if any(
        constraint.timestep == 0 and constraint.position == start
        for constraint in agent_constraints
    ):
        return None

    # Build lookup sets once per low-level search, not once per move.
    vertex_constraints = {
        (constraint.timestep, constraint.position)
        for constraint in agent_constraints
        if constraint.position is not None
    }
    edge_constraints = {
        (
            constraint.timestep,
            constraint.edge[0],
            constraint.edge[1],
        )
        for constraint in agent_constraints
        if constraint.edge is not None
    }

    start_state = (start, 0)

    frontier = [(distances[start], 0, start)]

    came_from = {start_state: None}
    visited = {start_state}

    # Allow time to wait or take a detour after the latest constraint.
    latest_constraint_time = max(
        (constraint.timestep for constraint in constraints),
        default=0,
    )
    horizon = warehouse.rows * warehouse.cols + latest_constraint_time + 1

    while frontier:
        _, timestep, current = heapq.heappop(frontier)
        state = (current, timestep)

        # Finishing parks forever, including all future constrained wait edges.
        future_goal_constraint = any(
            (constraint.position == goal and constraint.timestep > timestep)
            or (constraint.edge == (goal, goal) and constraint.timestep >= timestep)
            for constraint in agent_constraints
        )

        if current == goal and not future_goal_constraint:
            path = []
            while state is not None:
                position, _ = state
                path.append(position)
                state = came_from[state]
            return list(reversed(path))

        if timestep >= horizon:
            continue

        valid_neighbors = (
            neighbors_by_position[current]
            if neighbors_by_position is not None
            else warehouse.get_neighbors(current)
        )
        for next_position in [current, *valid_neighbors]:
            next_timestep = timestep + 1

            if _is_constrained_indexed(
                current,
                next_position,
                next_timestep,
                vertex_constraints,
                edge_constraints,
            ):
                continue

            next_state = (next_position, next_timestep)
            if next_state in visited:
                continue

            visited.add(next_state)
            came_from[next_state] = state

            priority = next_timestep + distances[next_position]

            heapq.heappush(
                frontier,
                (priority, next_timestep, next_position),
            )

    return None


def cbs(
    warehouse: Warehouse,
    agents: list[Agent],
    diagnostics: bool = False,
    max_high_level_nodes: int | None = None,
) -> dict[str, list[Position]] | None:
    """Find conflict-free paths using Conflict-Based Search.

    Set ``diagnostics=True`` to print search statistics when a solution
    is found. Diagnostics are off by default to keep benchmark output tidy.

    Set ``max_high_level_nodes`` to a positive integer to cap the number of
    high-level CBS nodes expanded. If the limit is reached, return ``None``.
    A limit-triggered ``None`` means the search was stopped, not that the
    problem has been proven unsolvable. ``None`` disables the limit.
    """
    if max_high_level_nodes is not None and max_high_level_nodes < 1:
        raise ValueError("max_high_level_nodes must be at least 1 or None.")

    cbs_start = time.perf_counter()

    if not agents:
        return {}

    agent_ids = [agent.agent_id for agent in agents]
    if len(agent_ids) != len(set(agent_ids)):
        raise ValueError("Agent IDs must be unique.")

    for agent in agents:
        agent.validate(warehouse)

    # Precompute valid neighbours once per CBS run, then reuse them in every
    # low-level A* search. Keep this optimization local to CBS.
    neighbors_by_position = {
        (row, col): warehouse.get_neighbors((row, col))
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }

    if len({a.start for a in agents}) != len(agents):
        return None
    if len({a.goal for a in agents}) != len(agents):
        return None
    distances_by_goal = {
        a.goal: distance_map(warehouse, a.goal, neighbors_by_position) for a in agents
    }

    # Profiling counters cover initial paths as well as CBS replanning.
    expanded_nodes = 0
    low_level_calls = 0
    low_level_total_ms = 0.0
    conflict_detection_ms = 0.0

    # Find an independent shortest path for every agent.
    initial_constraints: frozenset[Constraint] = frozenset()
    initial_paths: dict[str, list[Position]] = {}

    for agent in agents:
        low_level_calls += 1
        low_level_start = time.perf_counter()

        path = _constrained_astar(
            warehouse,
            agent.agent_id,
            agent.start,
            agent.goal,
            initial_constraints,
            neighbors_by_position,
            distances_by_goal[agent.goal],
        )

        low_level_total_ms += (
            time.perf_counter() - low_level_start
        ) * 1000

        if path is None:
            return None

        initial_paths[agent.agent_id] = path

    def make_node(
        constraints: frozenset[Constraint],
        paths: dict[str, list[Position]],
    ) -> CBSNode:
        nonlocal conflict_detection_ms

        conflict_start = time.perf_counter()
        conflicts = detect_conflicts(paths)
        conflict_detection_ms += (
            time.perf_counter() - conflict_start
        ) * 1000

        cost = sum(len(path) - 1 for path in paths.values())
        return CBSNode(constraints, paths, cost, conflicts)

    # Lower total path cost is explored first.
    tie_breaker = count()
    initial_node = make_node(initial_constraints, initial_paths)
    frontier = [(initial_node.cost, next(tie_breaker), initial_node)]
    seen_constraints = {initial_constraints}

    while frontier:
        # Stop before expanding a node if the configured search budget is spent.
        if (
            max_high_level_nodes is not None
            and expanded_nodes >= max_high_level_nodes
        ):
            return None

        _, _, node = heapq.heappop(frontier)
        expanded_nodes += 1

        # A solution is complete when no conflicts remain.
        if not node.conflicts:
            if diagnostics:
                total_elapsed_ms = (
                    time.perf_counter() - cbs_start
                ) * 1000

                print(
                    "CBS diagnostics:\n"
                    f"  Total runtime: {total_elapsed_ms:.2f} ms\n"
                    f"  High-level nodes expanded: {expanded_nodes}\n"
                    f"  Low-level A* calls: {low_level_calls}\n"
                    f"  Time in low-level A*: {low_level_total_ms:.2f} ms\n"
                    f"  Time in conflict detection: "
                    f"{conflict_detection_ms:.2f} ms"
                )

            return node.paths

        # Resolve the earliest conflict first.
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
                raise ValueError(
                    f"Unknown conflict type: {conflict.conflict_type}"
                )

            new_constraints = node.constraints | {constraint}
            if new_constraints in seen_constraints:
                continue

            seen_constraints.add(new_constraints)

            agent = next(
                item for item in agents if item.agent_id == agent_id
            )

            low_level_calls += 1
            low_level_start = time.perf_counter()

            new_path = _constrained_astar(
                warehouse,
                agent_id,
                agent.start,
                agent.goal,
                new_constraints,
                neighbors_by_position,
                distances_by_goal[agent.goal],
            )

            low_level_total_ms += (
                time.perf_counter() - low_level_start
            ) * 1000

            if new_path is None:
                continue

            new_paths = dict(node.paths)
            new_paths[agent_id] = new_path

            child = make_node(new_constraints, new_paths)
            heapq.heappush(
                frontier,
                (child.cost, next(tie_breaker), child),
            )

    # No conflict-free solution was found.
    return None
