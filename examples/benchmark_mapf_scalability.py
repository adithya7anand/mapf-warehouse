
"""Benchmark MAPF planner scalability on progressively larger warehouses.

Run from the project root:
    uv run python .\\examples\\benchmark_mapf_scalability.py
    uv run python .\\examples\\benchmark_mapf_scalability.py --runs 2

This script does not modify planner implementations or the existing benchmark.
CBS is capped by high-level node expansions. The hybrid planner is tested
only on the baseline scenario because its internal CBS fallback is unbounded.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from compare_mapf_planners_multi_scenario import (
    benchmark_one,
    planner_definitions,
)

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.models import Agent, Warehouse

CBS_NODE_LIMIT = 1_000


def build_scalability_scenarios(
) -> dict[str, tuple[Warehouse, list[Agent]]]:
    """Create deterministic open-grid scenarios with increasing agent counts."""
    specifications = [
        ("baseline_5_robots", 10, 12, 5),
        ("medium_10_robots", 15, 20, 10),
        ("large_15_robots", 20, 25, 15),
    ]

    scenarios = {}

    for name, rows, cols, robot_count in specifications:
        warehouse = Warehouse(rows=rows, cols=cols, obstacles=set())

        # Spread starts across the top and goals across the bottom.
        # Reverse goal ordering to create crossing interactions.
        start_columns = [
            round(i * (cols - 1) / (robot_count - 1))
            for i in range(robot_count)
        ]
        goal_columns = list(reversed(start_columns))

        agents = [
            Agent(
                agent_id=f"R{i + 1}",
                start=(0, start_columns[i]),
                goal=(rows - 1, goal_columns[i]),
            )
            for i in range(robot_count)
        ]

        # Fail early if a scenario ever gets changed into an invalid layout.
        for agent in agents:
            agent.validate(warehouse)

        if len({agent.start for agent in agents}) != robot_count:
            raise ValueError(f"{name}: duplicate start positions")
        if len({agent.goal for agent in agents}) != robot_count:
            raise ValueError(f"{name}: duplicate goal positions")

        scenarios[name] = (warehouse, agents)

    return scenarios


def scalability_planners(
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Use existing planners with a bounded standalone CBS configuration."""
    return [
        ("A* (independent)", planner, kwargs)
        for name, planner, kwargs in planner_definitions()
        if name == "A* (independent)"
    ] + [
        ("Prioritized Planning", prioritized_planning, {}),
        (
            f"CBS (max {CBS_NODE_LIMIT} nodes)",
            cbs,
            {"max_high_level_nodes": CBS_NODE_LIMIT},
        ),
        ("ECBS (weight=1.5)", ecbs, {"weight": 1.5}),
        ("PBS", pbs, {}),
        ("Pure WHCA* (window=10)", pure_whca_star, {"window_size": 10}),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark MAPF planner scalability."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Runs per planner and scenario (default: 1).",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    scenarios = build_scalability_scenarios()
    results: list[dict[str, Any]] = []
    planners = scalability_planners()

    # Hybrid WHCA* is deliberately restricted to the baseline: its CBS
    # fallback does not expose a node limit.
    baseline_planners = planners + [
        ("Hybrid WHCA* + CBS (window=10)", whca_star, {"window_size": 10})
    ]

    print("MAPF scalability benchmark")
    print(f"Runs per planner/scenario: {args.runs}")
    print(f"Standalone CBS high-level node limit: {CBS_NODE_LIMIT}")
    print("Note: A* plans independently and does not avoid inter-agent conflicts.")
    print("Note: CBS reaching its node limit is not proof of unsolvability.")
    print()

    for scenario_name, (warehouse, agents) in scenarios.items():
        print("=" * 90)
        print(
            f"{scenario_name}: {warehouse.rows}x{warehouse.cols}, "
            f"{len(agents)} robots, {len(warehouse.obstacles)} obstacles"
        )

        active_planners = (
            baseline_planners
            if scenario_name == "baseline_5_robots"
            else planners
        )

        for name, planner, kwargs in active_planners:
            print(f"  Running {name}...")
            result = benchmark_one(
                name,
                planner,
                kwargs,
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
        / "mapf_planner_scalability_benchmark.csv"
    )
    fieldnames = [
        "scenario",
        "warehouse_size",
        "obstacles",
        "robots",
        "planner",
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
    print(f"Scalability results saved to: {csv_path}")
    print("Note: this scalability CSV is overwritten on each run.")


if __name__ == "__main__":
    main()
