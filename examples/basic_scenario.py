from mapf_warehouse.models import Agent, Warehouse
from mapf_warehouse.visualization import plot_warehouse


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

    print(f"Warehouse: {warehouse.rows} rows x {warehouse.cols} columns")
    print(f"Obstacles: {len(warehouse.obstacles)}")
    print(f"Agents: {len(agents)}")

    plot_warehouse(warehouse, agents)


if __name__ == "__main__":
    main()
