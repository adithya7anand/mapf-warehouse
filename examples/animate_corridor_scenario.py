
from mapf_warehouse.animation import animate_warehouse
from mapf_warehouse.models import Agent, Warehouse


def main():
    # Create a warehouse with a narrow passage through a vertical wall.
    warehouse = Warehouse(
        rows=6,
        cols=8,
        obstacles={
            (0, 3),
            (1, 3),
            (3, 3),
            (4, 3),
            (5, 3),
        },
    )

    # Two robots must cross the same narrow passage in opposite directions.
    agents = [
        Agent(agent_id="R1", start=(2, 0), goal=(2, 7)),
        Agent(agent_id="R2", start=(2, 7), goal=(2, 0)),
    ]

    animate_warehouse(
        warehouse,
        agents,
        interval=700,
        planning_mode="cbs",
    )


if __name__ == "__main__":
    main()
