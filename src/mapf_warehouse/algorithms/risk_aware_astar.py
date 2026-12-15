"""Risk-aware A* path planning using per-cell congestion estimates."""

import heapq
from collections.abc import Callable
from math import isfinite

from mapf_warehouse.algorithms.astar import manhattan_distance
from mapf_warehouse.models import Position, Warehouse


def risk_aware_astar(
    warehouse: Warehouse,
    start: Position,
    goal: Position,
    risk_at: Callable[[Position], float],
    risk_weight: float = 5.0,
) -> list[Position] | None:
    """Find a path minimizing movement cost plus destination-cell risk.

    The start cell is excluded from path cost. Each subsequent cell costs
    1 + risk_weight * risk_at(cell). A Manhattan heuristic remains admissible
    because every movement costs at least 1.
    """
    if not warehouse.is_valid(start):
        raise ValueError(f"Invalid start position: {start}")
    if not warehouse.is_valid(goal):
        raise ValueError(f"Invalid goal position: {goal}")
    if not isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")

    start_risk = risk_at(start)
    if not 0.0 <= start_risk <= 1.0:
        raise ValueError("Risk values must be between 0 and 1")

    frontier = [(manhattan_distance(start, goal), 0.0, start)]
    came_from: dict[Position, Position | None] = {start: None}
    cost_so_far: dict[Position, float] = {start: 0.0}

    while frontier:
        _, current_cost, current = heapq.heappop(frontier)

        if current_cost != cost_so_far[current]:
            continue

        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            return list(reversed(path))

        for neighbor in warehouse.get_neighbors(current):
            risk = risk_at(neighbor)
            if not 0.0 <= risk <= 1.0:
                raise ValueError("Risk values must be between 0 and 1")

            new_cost = current_cost + 1.0 + risk_weight * risk

            if (
                neighbor not in cost_so_far
                or new_cost < cost_so_far[neighbor]
            ):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + manhattan_distance(neighbor, goal)
                heapq.heappush(frontier, (priority, new_cost, neighbor))

    return None
