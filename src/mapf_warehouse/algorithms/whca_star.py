"""Windowed Hierarchical Cooperative A* (WHCA*) for warehouse MAPF."""

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.algorithms.ecbs import ecbs, ecbs_window
from mapf_warehouse.models import Agent, Position, Warehouse


@dataclass(frozen=True)
class RollingHorizonPlan:
    """One conflict-free WHCA* window and the prefix to execute."""

    window_paths: dict[str, list[Position]]
    committed_paths: dict[str, list[Position]]
    window_size: int
    commit_steps: int
    priority_start: int


def plan_whca_window(
    warehouse: Warehouse,
    agents: list[Agent],
    *,
    window_size: int,
    commit_steps: int,
    priority_start: int = 0,
    planner: Literal["whca_star", "ecbs", "ecbs_full_trip"] = "whca_star",
    ecbs_weight: float = 1.5,
    ecbs_max_high_level_nodes: int | None = None,
    risk_at: Callable[[Position, int], float] | None = None,
    risk_weight: float = 0.0,
    risk_wait_penalty: float = 0.0,
) -> RollingHorizonPlan | None:
    """Plan a conflict-free window and return only its requested commit prefix.

    Call again with observed positions after ``commit_steps`` moves, or sooner
    when a goal changes. The returned full window is for inspection; callers
    execute only ``committed_paths`` before replanning. ``ecbs`` resolves only
    this window using a terminal-distance objective; ``ecbs_full_trip`` retains
    the older solve-to-goal-then-truncate behavior for comparison.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if not 1 <= commit_steps <= window_size:
        raise ValueError("commit_steps must be between 1 and window_size.")
    if priority_start < 0:
        raise ValueError("priority_start cannot be negative.")
    if planner not in {"whca_star", "ecbs", "ecbs_full_trip"}:
        raise ValueError("planner must be 'whca_star', 'ecbs', or 'ecbs_full_trip'.")
    if not isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative.")
    if not isfinite(risk_wait_penalty) or risk_wait_penalty < 0:
        raise ValueError("risk_wait_penalty must be finite and non-negative.")
    if risk_weight > 0 and risk_at is None:
        raise ValueError("risk_at is required when risk_weight is positive.")
    if not agents:
        return RollingHorizonPlan({}, {}, window_size, commit_steps, 0)

    for agent in agents:
        agent.validate(warehouse)
    agent_ids = [agent.agent_id for agent in agents]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique.")
    if len({agent.start for agent in agents}) != len(agents):
        return None
    if len({agent.goal for agent in agents}) != len(agents):
        return None

    if planner in {"ecbs", "ecbs_full_trip"}:
        if planner == "ecbs_full_trip" and risk_wait_penalty:
            raise ValueError("ecbs_full_trip does not support risk_wait_penalty")
        backend = ecbs_window if planner == "ecbs" else ecbs
        window_options = {
            "window_size": window_size, "risk_wait_penalty": risk_wait_penalty,
        } if planner == "ecbs" else {}
        full_paths = backend(
            warehouse,
            agents,
            weight=ecbs_weight,
            max_high_level_nodes=ecbs_max_high_level_nodes,
            risk_at=risk_at,
            risk_weight=risk_weight,
            **window_options,
        )
        if full_paths is None:
            return None
        # The legacy full-trip backend is explicitly named. Windowed ECBS
        # already returns exactly w+1 positions; only legacy paths need padding.
        paths = {
            agent_id: (path[: window_size + 1]
                       + [path[-1]] * max(0, window_size + 1 - len(path)))
            for agent_id, path in full_paths.items()
        }
        if detect_conflicts(paths):
            return None
        committed = {
            agent_id: path[: commit_steps + 1]
            for agent_id, path in paths.items()
        }
        return RollingHorizonPlan(
            paths, committed, window_size, commit_steps, priority_start % len(agents)
        )

    count = len(agents)
    first_priority = priority_start % count
    for attempt in range(count):
        candidate_start = (first_priority + attempt) % count
        ordered = [agents[(candidate_start + offset) % count] for offset in range(count)]
        paths: dict[str, list[Position]] = {}
        for agent in ordered:
            segment = _windowed_a_star(
                warehouse, agent, agent.start, paths, window_size,
                risk_at=risk_at,
                risk_weight=risk_weight,
                risk_wait_penalty=risk_wait_penalty,
            )
            if segment is None:
                break
            segment.extend([segment[-1]] * (window_size + 1 - len(segment)))
            paths[agent.agent_id] = segment
        if len(paths) != count or detect_conflicts(paths):
            continue
        committed = {
            agent_id: path[: commit_steps + 1]
            for agent_id, path in paths.items()
        }
        return RollingHorizonPlan(
            paths, committed, window_size, commit_steps, candidate_start
        )
    return None


def whca_star(
    warehouse: Warehouse,
    agents: list[Agent],
    window_size: int = 5,
) -> dict[str, list[Position]] | None:
    """Plan cooperative paths in rolling time windows.

    Agents are planned one at a time, reserving the space-time paths of agents
    planned earlier in that window. To reduce priority-induced deadlocks, the
    starting priority rotates between windows and alternate cyclic priorities
    are tried if a window cannot be planned. Returns conflict-free complete
    paths, or ``None`` if the bounded search cannot make progress.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if not agents:
        return {}

    for agent in agents:
        agent.validate(warehouse)

    agent_ids = [agent.agent_id for agent in agents]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique.")

    starts = [agent.start for agent in agents]
    if len(set(starts)) != len(starts):
        return None

    current_positions = {agent.agent_id: agent.start for agent in agents}
    complete_paths = {agent.agent_id: [agent.start] for agent in agents}
    agent_count = len(agents)
    priority_start = 0
    seen_states = {
        (tuple(current_positions[a.agent_id] for a in agents), priority_start)
    }
    max_windows = warehouse.rows * warehouse.cols * agent_count * 10

    for _ in range(max_windows):
        if all(current_positions[a.agent_id] == a.goal for a in agents):
            break

        window = plan_whca_window(
            warehouse,
            [
                Agent(agent.agent_id, current_positions[agent.agent_id], agent.goal)
                for agent in agents
            ],
            window_size=window_size,
            commit_steps=window_size,
            priority_start=priority_start,
        )
        if window is None:
            print(
                "WHCA*: rolling-window planning stalled in window "
                f"{_ + 1}; trying CBS fallback. Current positions: "
                f"{current_positions}"
            )
            return _cbs_fallback(warehouse, agents)
        window_paths = window.window_paths
        chosen_priority_start = window.priority_start

        # Commit only after a complete window has been planned successfully.
        for agent in agents:
            agent_id = agent.agent_id
            segment = window_paths[agent_id]
            complete_paths[agent_id].extend(segment[1:])
            current_positions[agent_id] = segment[-1]

        if all(current_positions[a.agent_id] == a.goal for a in agents):
            break

        # Rotate the next window's starting priority after the successful one.
        priority_start = (chosen_priority_start + 1) % agent_count
        configuration = tuple(current_positions[a.agent_id] for a in agents)
        state = (configuration, priority_start)
        if state in seen_states:
            print(
                "WHCA*: repeated joint configuration detected after "
                f"window {_ + 1}; trying CBS fallback. Current positions: "
                f"{current_positions}; next priority index: {priority_start}"
            )
            return _cbs_fallback(warehouse, agents)
        seen_states.add(state)
    else:
        print(
            "WHCA*: maximum number of windows reached; trying CBS fallback. "
            f"Current positions: {current_positions}"
        )
        return _cbs_fallback(warehouse, agents)

    # Check the complete paths, including transitions at window boundaries.
    conflicts = detect_conflicts(complete_paths)
    if conflicts:
        print(
            f"WHCA*: final path conflict detected ({conflicts}); "
            "trying CBS fallback."
        )
        return _cbs_fallback(warehouse, agents)

    return complete_paths


def _cbs_fallback(
    warehouse: Warehouse,
    agents: list[Agent],
) -> dict[str, list[Position]] | None:
    """Use complete CBS planning if rolling-window WHCA* stalls."""
    print("WHCA*: invoking CBS fallback...")
    result = cbs(warehouse, agents)
    if result is None:
        print("WHCA*: CBS fallback also found no solution.")
    else:
        print("WHCA*: CBS fallback found conflict-free paths.")
    return result


def _windowed_a_star(
    warehouse: Warehouse,
    agent: Agent,
    start: Position,
    reserved_paths: dict[str, list[Position]],
    window_size: int,
    risk_at: Callable[[Position, int], float] | None = None,
    risk_weight: float = 0.0,
    risk_wait_penalty: float = 0.0,
) -> list[Position] | None:
    """Find a goal path or the best reachable segment in one time window."""
    distances = _distance_map(warehouse, agent.goal)
    if start not in distances:
        return None

    start_state = (start, 0)
    frontier: list[tuple[float, float, int, Position]] = [
        (float(distances[start]), 0.0, 0, start)
    ]
    came_from: dict[
        tuple[Position, int], tuple[Position, int] | None
    ] = {start_state: None}
    best_cost: dict[tuple[Position, int], float] = {start_state: 0.0}

    while frontier:
        _, current_cost, timestep, current = heapq.heappop(frontier)
        state = (current, timestep)
        if current_cost > best_cost.get(state, float("inf")):
            continue

        if current == agent.goal and all(
            reserved[min(t, len(reserved) - 1)] != current
            for reserved in reserved_paths.values()
            for t in range(timestep, window_size + 1)
        ):
            return _reconstruct_path(came_from, state)
        if timestep >= window_size:
            continue

        next_time = timestep + 1
        for neighbor in [current, *warehouse.get_neighbors(current)]:
            if neighbor not in distances:
                continue
            blocked = False
            for reserved in reserved_paths.values():
                other_now = reserved[min(timestep, len(reserved) - 1)]
                other_next = reserved[min(next_time, len(reserved) - 1)]

                # Vertex conflict at the next timestep.
                if neighbor == other_next:
                    blocked = True
                    break
                # Edge conflict: two agents swap positions in one timestep.
                if current == other_next and neighbor == other_now:
                    blocked = True
                    break

            if blocked:
                continue

            risk = 0.0 if risk_at is None else risk_at(neighbor, next_time)
            if not 0.0 <= risk <= 1.0:
                raise ValueError("Risk values must be between 0 and 1.")
            wait_penalty = risk_wait_penalty if neighbor == current else 0.0
            next_cost = current_cost + 1.0 + risk_weight * risk + wait_penalty
            next_state = (neighbor, next_time)
            if next_cost >= best_cost.get(next_state, float("inf")):
                continue
            came_from[next_state] = state
            best_cost[next_state] = next_cost
            priority = next_cost + distances[neighbor]
            heapq.heappush(
                frontier, (priority, next_cost, next_time, neighbor)
            )

    # The goal is outside this window; choose the reachable boundary state
    # closest to it, then reconstruct the segment to that state.
    candidates = [state for state in came_from if state[1] == window_size]
    if not candidates:
        return None

    endpoint = min(
        candidates,
        key=lambda state: (
            best_cost[state] + distances[state[0]],
            distances[state[0]],
            state[0],
        ),
    )
    return _reconstruct_path(came_from, endpoint)


def _distance_map(warehouse: Warehouse, goal: Position) -> dict[Position, int]:
    """Compatibility wrapper for the shared BFS heuristic."""
    return distance_map(warehouse, goal)


def _reconstruct_path(
    came_from: dict[
        tuple[Position, int], tuple[Position, int] | None
    ],
    state: tuple[Position, int],
) -> list[Position]:
    """Reconstruct a position-only path from a time-expanded search state."""
    path: list[Position] = []
    current_state: tuple[Position, int] | None = state
    while current_state is not None:
        position, _ = current_state
        path.append(position)
        current_state = came_from[current_state]
    path.reverse()
    return path
