"""Evaluate standard and risk-aware A* across multiple scenarios."""

import csv
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse

RISK_WEIGHTS = (0.0, 1.0, 2.0, 5.0, 10.0)



def build_scenarios():
    """Return distinct deterministic layouts and synthetic risk maps."""
    definitions = [
        # Open layout: direct high-risk route, low-risk detour.
        ("open_grid", 7, 9, set(), "horizontal"),

        # Central obstacles; high risk is placed on traversable side routes.
        (
            "central_barrier",
            7,
            9,
            {(r, 4) for r in range(1, 6)},
            "side_routes",
        ),

        # One opening through a barrier; test risk around the opening.
        (
            "left_corridor",
            7,
            9,
            {(r, 3) for r in range(7) if r != 5},
            "opening",
        ),

        # A different barrier opening and risk distribution.
        (
            "right_corridor",
            7,
            9,
            {(r, 5) for r in range(7) if r != 1},
            "upper_route",
        ),

        # Two barriers with staggered openings.
        (
            "two_barriers",
            9,
            11,
            ({(r, 3) for r in range(1, 8) if r != 2}
             | {(r, 7) for r in range(1, 8) if r != 6}),
            "middle_band",
        ),

        # Narrow layout where a detour costs extra moves.
        (
            "narrow_warehouse",
            5,
            9,
            {(1, 2), (3, 2), (1, 6), (3, 6)},
            "horizontal",
        ),
    ]

    scenarios = []

    for name, rows, cols, obstacles, pattern in definitions:
        warehouse = Warehouse(
            rows=rows,
            cols=cols,
            obstacles=obstacles,
        )
        start = (rows // 2, 0)
        goal = (rows // 2, cols - 1)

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
                elif pattern == "side_routes":
                    high_risk = (
                        col in (3, 5)
                        and row in (1, 2, 4, 5)
                    )
                elif pattern == "opening":
                    # Risky cells beyond the mandatory barrier opening.
                    high_risk = row == 5 and col in (4, 5, 6)
                elif pattern == "upper_route":
                    # Risky cells beyond the upper barrier opening.
                    high_risk = row == 1 and col in (6, 7)
                elif pattern == "middle_band":
                    # Risk on the upper crossing route after the first opening.
                    high_risk = row == 2 and col in (4, 5, 6)
                else:
                    high_risk = False

                risks[position] = 0.9 if high_risk else 0.05

        high_risk_cells = sum(
            risk >= 0.9 for risk in risks.values()
        )

        scenarios.append(
            (
                name,
                warehouse,
                start,
                goal,
                risks,
            )
        )

        print(
            f"Scenario audit: {name}, "
            f"traversable cells={len(risks)}, "
            f"high-risk cells={high_risk_cells}, "
            f"start={start}, goal={goal}"
        )

    return scenarios



def cumulative_risk(path, risks):
    """Sum destination-cell risk, excluding the start cell."""
    return sum(risks[position] for position in path[1:])


def main():
    output_dir = Path("results/drop3f_v4")
    output_dir.mkdir(parents=True, exist_ok=True)

    scenarios = build_scenarios()
    results = []

    for scenario_name, warehouse, start, goal, risks in scenarios:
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
        summary_file.write(f"Scenarios: {len(scenarios)}\n")
        summary_file.write(f"Risk weights: {RISK_WEIGHTS}\n")
        summary_file.write(f"Planner runs: {len(results)}\n\n")

        for scenario_name, *_ in scenarios:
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
    print(f"Scenarios: {len(scenarios)}")
    print(f"Risk weights: {RISK_WEIGHTS}")
    print(f"Planner runs: {len(results)}")


if __name__ == "__main__":
    main()
