"""Evaluate standard and risk-aware A* across multiple scenarios."""

import csv
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse

RISK_WEIGHTS = (0.0, 1.0, 2.0, 5.0, 10.0)


def build_scenarios():
    """Return deterministic warehouse layouts and illustrative risk maps."""
    definitions = [
        ("open_grid", 7, 9, set(), "horizontal"),
        ("central_barrier", 7, 9, {(r, 4) for r in range(1, 6)}, "vertical"),
        ("left_corridor", 7, 9, {(r, 3) for r in range(7) if r != 5}, "horizontal"),
        ("right_corridor", 7, 9, {(r, 5) for r in range(7) if r != 1}, "horizontal"),
        ("two_barriers", 9, 11, {(r, 3) for r in range(1, 8) if r != 2}
         | {(r, 7) for r in range(1, 8) if r != 6}, "vertical"),
        ("narrow_warehouse", 5, 9, {(1, 2), (3, 2), (1, 6), (3, 6)}, "horizontal"),
    ]

    scenarios = []

    for name, rows, cols, obstacles, pattern in definitions:
        warehouse = Warehouse(rows=rows, cols=cols, obstacles=obstacles)
        start = (rows // 2, 0)
        goal = (rows // 2, cols - 1)

        # Deterministic synthetic risks, varying by scenario.
        risks = {}
        for row in range(rows):
            for col in range(cols):
                position = (row, col)
                if not warehouse.is_valid(position):
                    continue

                if pattern == "horizontal":
                    high_risk = (
                        row == rows // 2
                        and cols // 3 <= col < 2 * cols // 3
                    )
                elif pattern == "vertical":
                    high_risk = (
                        col == cols // 2
                        and rows // 3 <= row < 2 * rows // 3
                    )
                else:
                    high_risk = False

                risks[position] = 0.9 if high_risk else 0.05

        scenarios.append((name, warehouse, start, goal, risks))

    return scenarios


def cumulative_risk(path, risks):
    """Sum destination-cell risk, excluding the start cell."""
    return sum(risks[position] for position in path[1:])


def main():
    output_dir = Path("results/drop3f_v2")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for scenario_name, warehouse, start, goal, risks in build_scenarios():
        for weight in RISK_WEIGHTS:
            planners = [
                (
                    "standard_astar",
                    lambda warehouse=warehouse, start=start, goal=goal: (
                        astar(warehouse, start, goal)
                    ),
                ),
                (
                    "risk_aware_astar",
                    lambda warehouse=warehouse, start=start, goal=goal,
                    risks=risks, weight=weight: risk_aware_astar(
                        warehouse,
                        start,
                        goal,
                        risk_at=lambda position, risks=risks: risks[position],
                        risk_weight=weight,
                    ),
                ),
            ]


            for planner_name, planner in planners:
                started = time.perf_counter()
                path = planner()
                elapsed_ms = (time.perf_counter() - started) * 1000

                found = path is not None
                moves = len(path) - 1 if found else None
                risk = cumulative_risk(path, risks) if found else None
                objective_cost = (
                    moves + weight * risk if found else None
                )

                results.append({
                    "scenario": scenario_name,
                    "planner": planner_name,
                    "risk_weight": weight,
                    "found": found,
                    "moves": moves,
                    "cumulative_risk": (
                        f"{risk:.6f}" if risk is not None else ""
                    ),
                    "objective_cost": (
                        f"{objective_cost:.6f}"
                        if objective_cost is not None else ""
                    ),
                    "planning_time_ms": f"{elapsed_ms:.6f}",
                })

    csv_path = output_dir / "multi_scenario_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    summary_path = output_dir / "multi_scenario_summary.txt"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        summary_file.write("Drop 3F: Multi-Scenario A* Evaluation\n")
        summary_file.write("=" * 42 + "\n")
        summary_file.write(
            "Synthetic deterministic risk maps; not measured warehouse data.\n"
        )
        summary_file.write(f"Scenarios: {len(build_scenarios())}\n")
        summary_file.write(f"Risk weights: {RISK_WEIGHTS}\n")
        summary_file.write(f"Planner runs: {len(results)}\n\n")

        for scenario_name, *_ in build_scenarios():
            summary_file.write(f"{scenario_name}\n")
            for weight in RISK_WEIGHTS:
                pair = [
                    row for row in results
                    if row["scenario"] == scenario_name
                    and row["risk_weight"] == weight
                ]
                summary_file.write(f"  Risk weight {weight:g}:\n")
                for row in pair:
                    summary_file.write(
                        f"    {row['planner']}: "
                        f"found={row['found']}, moves={row['moves']}, "
                        f"risk={row['cumulative_risk']}, "
                        f"cost={row['objective_cost']}\n"
                    )
            summary_file.write("\n")

    print(f"CSV saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Scenarios: {len(build_scenarios())}")
    print(f"Risk weights: {RISK_WEIGHTS}")
    print(f"Planner runs: {len(results)}")


if __name__ == "__main__":
    main()
