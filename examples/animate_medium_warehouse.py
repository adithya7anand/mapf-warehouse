from mapf_warehouse.animation import animate_warehouse
from mapf_warehouse.models import Agent, Warehouse


def main() -> None:
    # Medium-complexity warehouse: 10 rows x 12 columns.
    # Shelf blocks create several aisles and cross-aisle openings.
    warehouse = Warehouse(
        rows=10,
        cols=12,
        obstacles={
            # Upper-left shelving block
            (1, 2), (1, 3),
            (2, 2), (2, 3),
            (3, 2), (3, 3),

            # Lower-left shelving block
            (5, 2), (5, 3),
            (6, 2), (6, 3),
            (7, 2), (7, 3),

            # Upper-middle shelving block
            (0, 5), (0, 6),
            (1, 5), (1, 6),
            (2, 5), (2, 6),

            # Middle shelving block
            (4, 5), (4, 6),
            (5, 5), (5, 6),
            (6, 5), (6, 6),

            # Lower-middle shelving block
            (8, 5), (8, 6),
            (9, 5), (9, 6),

            # Upper-right shelving block
            (1, 8), (1, 9),
            (2, 8), (2, 9),
            (3, 8), (3, 9),

            # Lower-right shelving block
            (5, 8), (5, 9),
            (6, 8), (6, 9),
            (7, 8), (7, 9),
        },
    )

    # Four robots travel between opposite sides of the warehouse.
    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(9, 11)),
        Agent(agent_id="R2", start=(9, 0), goal=(0, 11)),
        Agent(agent_id="R3", start=(0, 11), goal=(9, 0)),
        Agent(agent_id="R4", start=(9, 11), goal=(0, 0)),
    ]

    for agent in agents:
        agent.validate(warehouse)

    animate_warehouse(
        warehouse,
        agents,
        interval=500,
        planning_mode="cbs",
    )


if __name__ == "__main__":
    main()
