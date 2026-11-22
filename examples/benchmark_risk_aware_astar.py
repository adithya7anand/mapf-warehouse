"""Compare standard A* and risk-aware A* on a fixed risk map."""

import argparse
import csv
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse


def path_risk(path, risks):
    """Sum destination-cell risks, excluding the start cell."""
    return sum(risks[position] for position in path[1:])


def main():
    parser = argparse.ArgumentParser(
        description="Compare standard A* with risk-aware A*."
    )
    parser.add_argument("--risk-weight", type=float, default=5.0)
    parser.add_argument("--output-dir", default="results/drop3e")
    args = parser.parse_args()

    if args.risk_weight < 0:
        parser.error("--risk-weight must be non-negative")

    warehouse = Warehouse(
        rows=7,
        cols=9,
        obstacles={(1, 3), (2, 3), (3, 3), (5, 5), (4, 6)},
    )
    start = (3, 0)
    goal = (3, 8)

    # Fixed illustrative risk map: a congested corridor near the direct route.
    high_risk_cells = {
        (2, 4), (3, 4), (4, 4),
        (2, 5), (3, 5), (4, 5),
    }
    risks = {
        (row, col): (
            0.9 if (row, col) in high_risk_cells else 0.05
        )
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }

    planners = {
        "standard_astar": lambda: astar(warehouse, start, goal),
        "risk_aware_astar": lambda: risk_aware_astar(
            warehouse,
            start,
            goal,
            risk_at=lambda position: risks[position],
            risk_weight=args.risk_weight,
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, planner in planners.items():
        started = time.perf_counter()
        path = planner()
        elapsed_ms = (time.perf_counter() - started) * 1000

        if path is None:
            rows.append({
                "planner": name,
                "found": False,
                "moves": "",
                "cumulative_risk": "",
                "movement_cost": "",
                "risk_aware_cost": "",
                "planning_time_ms": f"{elapsed_ms:.6f}",
                "path": "",
            })
            continue

        moves = len(path) - 1
        cumulative_risk = path_risk(path, risks)
        movement_cost = float(moves)
        risk_aware_cost = movement_cost + args.risk_weight * cumulative_risk

        rows.append({
            "planner": name,
            "found": True,
            "moves": moves,
            "cumulative_risk": f"{cumulative_risk:.6f}",
            "movement_cost": f"{movement_cost:.6f}",
            "risk_aware_cost": f"{risk_aware_cost:.6f}",
            "planning_time_ms": f"{elapsed_ms:.6f}",
            "path": " -> ".join(map(str, path)),
        })

    csv_path = output_dir / "astar_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "astar_comparison_summary.txt"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        summary_file.write("Standard A* vs Risk-aware A*\n")
        summary_file.write("=" * 36 + "\n")
        summary_file.write(f"Start: {start}\nGoal: {goal}\n")
        summary_file.write(f"Risk weight: {args.risk_weight}\n")
        summary_file.write(
            "Risk map: illustrative fixed values; not measured warehouse data.\n\n"
        )

        for row in rows:
            summary_file.write(f"{row['planner']}\n")
            summary_file.write(f"  Found path: {row['found']}\n")
            if row["found"]:
                summary_file.write(f"  Moves: {row['moves']}\n")
                summary_file.write(
                    f"  Cumulative risk: {row['cumulative_risk']}\n"
                )
                summary_file.write(
                    f"  Movement cost: {row['movement_cost']}\n"
                )
                summary_file.write(
                    f"  Risk-aware cost: {row['risk_aware_cost']}\n"
                )
            summary_file.write(
                f"  Planning time (ms): {row['planning_time_ms']}\n\n"
            )

    print(f"CSV saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Risk weight: {args.risk_weight}")
    for row in rows:
        print(
            f"{row['planner']}: found={row['found']}, "
            f"moves={row['moves']}, risk={row['cumulative_risk']}, "
            f"time_ms={row['planning_time_ms']}"
        )


if __name__ == "__main__":
    main()
