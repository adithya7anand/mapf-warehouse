
"""Inspect selected paths in the Drop 3F v3 scenarios."""

import runpy
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar

SCENARIOS_TO_INSPECT = {
    "left_corridor",
    "right_corridor",
    "two_barriers",
    "central_barrier",
}

WEIGHT = 5.0


def path_risk(path, risks):
    return sum(risks[position] for position in path[1:])


def show_path(path, risks):
    if path is None:
        print("  No path found")
        return

    print(f"  Moves: {len(path) - 1}")
    print(f"  Cumulative risk: {path_risk(path, risks):.3f}")
    print(f"  Path: {path}")
    print(
        "  High-risk cells used:",
        [position for position in path[1:] if risks[position] >= 0.9],
    )


def main():
    scenario_file = (
        Path(__file__).resolve().parent
        / "evaluate_multi_scenario_astar_v3.py"
    )
    namespace = runpy.run_path(str(scenario_file))
    scenarios = namespace["build_scenarios"]()

    for name, warehouse, start, goal, risks in scenarios:
        if name not in SCENARIOS_TO_INSPECT:
            continue

        print(f"\n{name} (risk weight={WEIGHT})")

        standard_path = astar(warehouse, start, goal)
        aware_path = risk_aware_astar(
            warehouse,
            start,
            goal,
            risk_at=lambda position, risk_map=risks: risk_map[position],
            risk_weight=WEIGHT,
        )

        print("Standard A*:")
        show_path(standard_path, risks)

        print("Risk-aware A*:")
        show_path(aware_path, risks)


if __name__ == "__main__":
    main()
