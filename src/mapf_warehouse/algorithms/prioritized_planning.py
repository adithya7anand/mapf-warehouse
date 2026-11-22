import heapq

from mapf_warehouse.algorithms.astar import manhattan_distance
from mapf_warehouse.models import Agent, Position, Warehouse


def prioritized_planning(
    warehouse: Warehouse,
    agents: list[Agent],
) -> dict[str, list[Position]] | None:
    """Plan paths sequentially while avoiding previously planned robots.

    Returns a mapping from agent IDs to paths, or None if the chosen
    priority order cannot find a solution within the search horizon.
    """
    if not agents:
        return {}

    for agent in agents:
        agent.validate(warehouse)

    agent_ids = [agent.agent_id for agent in agents]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique.")

    paths: dict[str, list[Position]] = {}

    for agent in agents:
        path = _time_aware_astar(warehouse, agent, paths)
        if path is None:
            return None
        paths[agent.agent_id] = path

    return paths


def _time_aware_astar(
    warehouse: Warehouse,
    agent: Agent,
    reserved_paths: dict[str, list[Position]],
) -> list[Position] | None:
    """Find a path that respects earlier robots' space-time reservations."""
    start_state = (agent.start, 0)
    frontier = [
        (
            manhattan_distance(agent.start, agent.goal),
            0,
            agent.start,
        )
    ]
    came_from: dict[
        tuple[Position, int],
        tuple[Position, int] | None,
    ] = {start_state: None}
    visited_states = {start_state}

    horizon = (
        warehouse.rows * warehouse.cols
        + sum(len(path) for path in reserved_paths.values())
        + 1
    )

    while frontier:
        _, timestep, current = heapq.heappop(frontier)
        state = (current, timestep)

        if current == agent.goal:
            path = []
            while state is not None:
                position, _ = state
                path.append(position)
                state = came_from[state]
            return list(reversed(path))

        if timestep >= horizon:
            continue

        # Waiting is allowed, as well as moving to an adjacent cell.
        candidates = [current, *warehouse.get_neighbors(current)]

        for neighbor in candidates:
            next_time = timestep + 1
            blocked = False

            for reserved in reserved_paths.values():
                # A previously planned robot stays at its goal forever.
                other_now = reserved[min(timestep, len(reserved) - 1)]
                other_next = reserved[min(next_time, len(reserved) - 1)]

                # Two robots cannot occupy the same cell at the same time.
                if neighbor == other_next:
                    blocked = True
                    break

                # Two robots cannot swap cells in the same time step.
                if current == other_next and neighbor == other_now:
                    blocked = True
                    break

            if blocked:
                continue

            next_state = (neighbor, next_time)
            if next_state in visited_states:
                continue

            visited_states.add(next_state)
            came_from[next_state] = state

            priority = next_time + manhattan_distance(
                neighbor,
                agent.goal,
            )
            heapq.heappush(
                frontier,
                (priority, next_time, neighbor),
            )

    return None
