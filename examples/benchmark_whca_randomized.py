
"""Validate Pure WHCA* window sizes on fixed and randomized MAPF layouts.

Run from the project root:
    uv run python examples/benchmark_whca_randomized.py --runs 3
    uv run python examples/benchmark_whca_randomized.py --runs 3 --random-cases 20 --seed 42

This script does not modify planner implementations or existing benchmark CSVs.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import deque
from pathlib import Path
from typing import Any

from benchmark_mapf_congestion import build_congestion_scenarios
from compare_mapf_planners_multi_scenario import benchmark_one

from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse

WINDOW_SIZES = (10, 15, 20)


def open_cells(warehouse: Warehouse) -> list[tuple[int, int]]:
    """Return all traversable cells in row-major order."""
    return [
        (row, col)
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    ]


def all_open_cells_connected(warehouse: Warehouse) -> bool:
    """Return whether every traversable cell belongs to one component."""
    cells = open_cells(warehouse)
    if not cells:
        return False

    visited = {cells[0]}
    queue = deque([cells[0]])
    while queue:
        current = queue.popleft()
        for neighbor in warehouse.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return len(visited) == len(cells)


def make_random_scenario(
    rng: random.Random, case_number: int
) -> tuple[str, Warehouse, list[Agent]]:
    """Create a connected random warehouse with unique starts and goals."""
    for _attempt in range(500):
        rows = rng.randint(8, 12)
        cols = rng.randint(8, 12)
        obstacle_probability = rng.uniform(0.08, 0.20)
        obstacles = {
            (row, col)
            for row in range(rows)
            for col in range(cols)
            if rng.random() < obstacle_probability
        }
        warehouse = Warehouse(rows, cols, obstacles)
        if not all_open_cells_connected(warehouse):
            continue

        cells = open_cells(warehouse)
        robot_count = rng.randint(4, min(7, len(cells) // 2))
        if len(cells) < robot_count * 2:
            continue

        starts = rng.sample(cells, robot_count)
        start_set = set(starts)
        remaining = [cell for cell in cells if cell not in start_set]
        goals = rng.sample(remaining, robot_count)
        agents = [
            Agent(f"R{index + 1}", starts[index], goals[index])
            for index in range(robot_count)
        ]
        for agent in agents:
            agent.validate(warehouse)

        name = f"random_{case_number:03d}"
        return name, warehouse, agents

    raise RuntimeError(
        f"Could not generate connected random scenario {case_number} "
        "after 500 attempts. Try a different --seed."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Pure WHCA* window sizes on fixed and randomized "
            "connected warehouse layouts."
        )
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Repeated planner runs per scenario/window size (default: 3).",
    )
    parser.add_argument(
        "--random-cases",
        type=int,
        default=12,
        help="Number of randomized layouts to generate (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible layouts (default: 42).",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.random_cases < 0:
        parser.error("--random-cases cannot be negative")

    rng = random.Random(args.seed)
    scenarios: list[tuple[str, Warehouse, list[Agent]]] = [
        (name, warehouse, agents)
        for name, (warehouse, agents) in build_congestion_scenarios().items()
    ]
    for case_number in range(1, args.random_cases + 1):
        scenarios.append(make_random_scenario(rng, case_number))

    results: list[dict[str, Any]] = []
    print("Pure WHCA* window-size validation")
    print(f"Runs per scenario/window size: {args.runs}")
    print(f"Window sizes: {', '.join(map(str, WINDOW_SIZES))}")
    print(f"Randomized layouts: {args.random_cases}")
    print(f"Random seed: {args.seed}")
    print(f"Total layouts: {len(scenarios)}")
    print("Random layouts have connected traversable cells and unique starts/goals.")
    print("Existing planner code and existing benchmark CSVs are not modified.")
    print()

    for scenario_name, warehouse, agents in scenarios:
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
                    "random_seed": args.seed,
                    "randomized_case": scenario_name.startswith("random_"),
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
        / "mapf_whca_randomized_window_experiment.csv"
    )
    fieldnames = [
        "scenario",
        "warehouse_size",
        "obstacles",
        "robots",
        "planner",
        "window_size",
        "runs",
        "random_seed",
        "randomized_case",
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
    print(f"Results saved to: {csv_path}")
    print("Note: this experiment CSV is overwritten on each run.")


if __name__ == "__main__":
    main()
