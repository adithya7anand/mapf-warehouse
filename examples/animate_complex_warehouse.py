from mapf_warehouse.animation import animate_warehouse
from mapf_warehouse.models import Agent, Warehouse


def main() -> None:
    # Complex but connected warehouse: 10 rows x 12 columns.
    # Shelf blocks are separated by continuous horizontal and vertical aisles.
    shelf_columns = (2, 3, 5, 6, 9, 10)
    shelf_rows = (1, 2, 3, 6, 7, 8)

    warehouse = Warehouse(
        rows=10,
        cols=12,
        obstacles={
            (row, col)
            for row in shelf_rows
            for col in shelf_columns
        },
    )

    # All starts and goals are free, unique cells.
    # The robots use different aisles and cross-aisles to reach their destinations.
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
        interval=450,
        planning_mode="cbs",
    )


if __name__ == "__main__":
    main()
