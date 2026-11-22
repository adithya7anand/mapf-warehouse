from mapf_warehouse.animation import animate_warehouse
from mapf_warehouse.models import Agent, Warehouse


def main() -> None:
    warehouse = Warehouse(
        rows=6,
        cols=8,
        obstacles={
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        },
    )

    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(5, 7)),
        Agent(agent_id="R2", start=(5, 0), goal=(0, 7)),
        Agent(agent_id="R3", start=(0, 7), goal=(5, 0)),
    ]

    for agent in agents:
        agent.validate(warehouse)

    animate_warehouse(
        warehouse,
        agents,
        interval=700,
        planning_mode="whca_star"
    )


if __name__ == "__main__":
    main()
