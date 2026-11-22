"""Compare Pure WHCA* window sizes on the congestion scenarios.

Run from the project root:
    uv run python examples/benchmark_whca_window_sizes.py --runs 3
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from benchmark_mapf_congestion import build_congestion_scenarios
from compare_mapf_planners_multi_scenario import benchmark_one

from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star

WINDOW_SIZES = (5, 10, 15, 20)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Pure WHCA* window sizes on congestion scenarios."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Runs per scenario/window-size combination (default: 3).",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    scenarios = build_congestion_scenarios()
    results: list[dict[str, Any]] = []

    print("Pure WHCA* window-size experiment")
    print(f"Runs per scenario/window size: {args.runs}")
    print(f"Window sizes: {', '.join(map(str, WINDOW_SIZES))}")
    print("Existing planner code and congestion benchmark CSV are not modified.")
    print()

    for scenario_name, (warehouse, agents) in scenarios.items():
        print("=" * 80)
        print(
            f"{scenario_name}: {warehouse.rows}x{warehouse.cols}, "
            f"{len(agents)} robots, {len(warehouse.obstacles)} obstacles"
        )

        for window_size in WINDOW_SIZES:
            planner_name = f"Pure WHCA* (window={window_size})"
            print(f"  Running {planner_name}...")
            result = benchmark_one(
                planner_name,
                pure_whca_star,
                {"window_size": window_size},
                warehouse,
                agents,
                args.runs,
            )
            result.update(
                {
                    "scenario": scenario_name,
                    "warehouse_size": f"{warehouse.rows}x{warehouse.cols}",
                    "obstacles": len(warehouse.obstacles),
                    "robots": len(agents),
                    "window_size": window_size,
                    "runs": args.runs,
                }
            )
            results.append(result)

            print(
                f"    success={result['success_runs']}/{args.runs} "
                f"({result['success_rate_pct']:.1f}%), "
                f"avg_runtime={result['avg_runtime_s']:.4f}s, "
                f"arrival_cost="
                f"{result['avg_sum_of_costs_arrival_successful']}, "
                f"arrival_makespan="
                f"{result['avg_goal_arrival_makespan_successful']}"
            )
            if result["errors"]:
                print(f"    notes: {result['errors']}")

    csv_path = (
        Path(__file__).resolve().parent
        / "mapf_whca_window_size_experiment.csv"
    )
    fieldnames = [
        "scenario",
        "warehouse_size",
        "obstacles",
        "robots",
        "planner",
        "window_size",
        "runs",
        "success_runs",
        "failures",
        "success_rate_pct",
        "avg_runtime_s",
        "median_runtime_s",
        "avg_sum_of_costs_arrival_successful",
        "avg_goal_arrival_makespan_successful",
        "avg_physical_moves_successful",
        "avg_pre_goal_waits_successful",
        "errors",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results)

    print()
    print(f"Window-size results saved to: {csv_path}")
    print("Note: this experiment CSV is overwritten on each run.")


if __name__ == "__main__":
    main()
