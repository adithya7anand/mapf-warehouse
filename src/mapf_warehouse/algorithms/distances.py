"""Shared exact static-grid heuristics; callers own any per-solve caching."""

from collections import deque
from collections.abc import Mapping, Sequence

from mapf_warehouse.models import Position, Warehouse


def distance_map(
    warehouse: Warehouse,
    goal: Position,
    neighbors: Mapping[Position, Sequence[Position]] | None = None,
) -> dict[Position, int]:
    """BFS distances to a goal; unreachable cells are absent.

    These distances ignore robots and risk, so they lower-bound paths with
    nonnegative risk/wait penalties. No global cache can go stale if a caller
    changes the mutable warehouse obstacle set.
    """
    if not warehouse.is_valid(goal):
        raise ValueError(f"Invalid goal position: {goal}")
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        adjacent = neighbors[current] if neighbors is not None else warehouse.get_neighbors(current)
        for neighbor in adjacent:
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances
