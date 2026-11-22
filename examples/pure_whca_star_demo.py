
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse


def main():
    warehouse = Warehouse(
        rows=8,
        cols=8,
        obstacles=set(),
    )

    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(7, 7)),
        Agent(agent_id="R2", start=(7, 0), goal=(0, 7)),
    ]

    print("Testing pure WHCA* — CBS fallback is not called.")

    paths = pure_whca_star(
        warehouse,
        agents,
        window_size=5,
    )

    if paths is None:
        print("WHCA* FAILED to find a solution.")
        return

    conflicts = detect_conflicts(paths)

    if conflicts:
        print("WHCA* returned paths with conflicts.")
        return

    for agent_id, path in paths.items():
        print(f"{agent_id}: start={path[0]}, end={path[-1]}")
        print(f"  Path length: {len(path) - 1} moves")

    print("SUCCESS: Pure WHCA* found conflict-free paths.")


if __name__ == "__main__":
    main()
