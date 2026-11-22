from collections import deque

from mapf_warehouse.animation import animate_warehouse
from mapf_warehouse.models import Agent, Warehouse


def all_free_cells_connected(warehouse: Warehouse) -> bool:
    """Return True when every non-obstacle cell is reachable from every other."""
    start = next(
        (r, c)
        for r in range(warehouse.rows)
        for c in range(warehouse.cols)
        if (r, c) not in warehouse.obstacles
    )
    seen = {start}
    queue = deque([start])

    while queue:
        row, col = queue.popleft()
        for nxt in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            r, c = nxt
            if (
                0 <= r < warehouse.rows
                and 0 <= c < warehouse.cols
                and nxt not in warehouse.obstacles
                and nxt not in seen
            ):
                seen.add(nxt)
                queue.append(nxt)

    free_cells = warehouse.rows * warehouse.cols - len(warehouse.obstacles)
    return len(seen) == free_cells


def main() -> None:
    # Complex 10 x 12 warehouse: irregular shelves, narrow aisles,
    # offset openings, and several cross-aisle connections.
    warehouse = Warehouse(
        rows=10,
        cols=12,
        obstacles={
            # Upper-left shelves
            (1, 2), (1, 3), (1, 4),
            (2, 2), (2, 3), (2, 4),
            (3, 2), (3, 3),

            # Left-middle shelf and end cap
            (4, 1), (4, 2),
            (5, 1), (5, 2),
            (6, 1), (6, 2), (6, 3),

            # Upper-centre shelves, staggered
            (1, 6), (1, 7),
            (2, 6), (2, 7), (2, 8),
            (3, 7), (3, 8),

            # Centre-lower shelves
            (5, 5), (5, 6), (5, 7),
            (6, 5), (6, 6),
            (7, 5), (7, 6), (7, 7),

            # Upper-right shelving
            (1, 9), (1, 10),
            (2, 9), (2, 10),
            (3, 9), (3, 10), (3, 11),

            # Lower-right shelving, offset to form a chicane
            (6, 9),
            (7, 8), (7, 9),
            (8, 8), (8, 9), (8, 10),

            # Short end caps create additional turns
            (0, 3), (8, 3), (9, 8),
        },
    )

    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(9, 11)),
        Agent(agent_id="R2", start=(9, 0), goal=(0, 11)),
        Agent(agent_id="R3", start=(0, 11), goal=(9, 0)),
        Agent(agent_id="R4", start=(9, 11), goal=(0, 0)),
        Agent(agent_id="R5", start=(0, 5), goal=(9, 6)),
  #      Agent(agent_id="R6", start=(9, 5), goal=(0, 6)),
    ]

    # Validate starts/goals and check the floor plan is connected.
    for agent in agents:
        agent.validate(warehouse)

    if not all_free_cells_connected(warehouse):
        raise ValueError(
            "Warehouse layout contains disconnected free-space regions. "
            "Adjust the obstacles before running CBS."
        )

    print("Warehouse: 10 x 12")
    print(f"Obstacle cells: {len(warehouse.obstacles)}")
    print(f"Robots: {len(agents)}")
    print("Connectivity check: passed")
    print("Starting CBS planning and animation...")

    animate_warehouse(
        warehouse,
        agents,
        interval=400,
        planning_mode="whca_star"
    )


if __name__ == "__main__":
    main()
