import heapq

from mapf_warehouse.models import Position, Warehouse


def manhattan_distance(start: Position, goal: Position) -> int:
    """Estimate grid distance when movement is up, down, left, or right."""
    return abs(start[0] - goal[0]) + abs(start[1] - goal[1])


def astar(
    warehouse: Warehouse,
    start: Position,
    goal: Position,
) -> list[Position] | None:
    """Find a shortest path using A*; return None if no path exists."""
    if not warehouse.is_valid(start):
        raise ValueError(f"Invalid start position: {start}")

    if not warehouse.is_valid(goal):
        raise ValueError(f"Invalid goal position: {goal}")

    frontier = [(manhattan_distance(start, goal), 0, start)]
    came_from: dict[Position, Position | None] = {start: None}
    cost_so_far: dict[Position, int] = {start: 0}

    while frontier:
        _, current_cost, current = heapq.heappop(frontier)

        # Ignore stale entries left in the priority queue.
        if current_cost != cost_so_far[current]:
            continue

        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            return list(reversed(path))

        for neighbor in warehouse.get_neighbors(current):
            new_cost = cost_so_far[current] + 1

            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current

                priority = new_cost + manhattan_distance(neighbor, goal)
                heapq.heappush(frontier, (priority, new_cost, neighbor))

    return None
