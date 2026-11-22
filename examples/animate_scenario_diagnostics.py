from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.ecbs import ecbs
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

    # Plan once for path-level diagnostics before launching the animation.
    planned_paths = ecbs(warehouse, agents, weight=1.5)
    if planned_paths is None:
        print("ECBS found no conflict-free solution; animation skipped.")
        return

    print("\nECBS path diagnostics")
    total_cost = 0
    for agent in agents:
        path = planned_paths[agent.agent_id]
        path_cost = len(path) - 1
        total_cost += path_cost
        print(f"  {agent.agent_id}: {path}")
        print(f"    Path cost: {path_cost} moves")

    print(f"Total path cost: {total_cost} moves")
    conflicts = detect_conflicts(planned_paths)
    print(f"Conflicts across complete paths: {len(conflicts)}")
    for conflict in conflicts:
        print(
            f"  {conflict.conflict_type} conflict at time "
            f"{conflict.timestep}: {conflict.agent1} and {conflict.agent2}"
        )
    if not conflicts:
        print("PASS: no vertex or edge-swap conflicts across the complete paths.")

    # animate_warehouse currently plans internally, so this runs ECBS again.
    animate_warehouse(
        warehouse,
        agents,
        interval=700,
        planning_mode="ecbs",
    )


if __name__ == "__main__":
    main()
