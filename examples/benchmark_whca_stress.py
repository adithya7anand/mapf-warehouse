
"""Stress-test Pure WHCA* across denser randomized warehouse layouts.

Run from the project root:
    uv run python examples/benchmark_whca_stress.py
    uv run python examples/benchmark_whca_stress.py --random-cases 50 --runs 3

Uses the same generated layouts for every window size.
Does not modify existing benchmark scripts or CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import deque
from pathlib import Path
from typing import Any

from benchmark_mapf_congestion import build_congestion_scenarios
from compare_mapf_planners_multi_scenario import benchmark_one

from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse

WINDOW_SIZES = (10, 15, 20, 30)


def open_cells(warehouse: Warehouse) -> list[tuple[int, int]]:
    return [
        (r, c)
        for r in range(warehouse.rows)
        for c in range(warehouse.cols)
        if warehouse.is_valid((r, c))
    ]


def connected(warehouse: Warehouse) -> bool:
    cells = open_cells(warehouse)
    if not cells:
        return False

    seen = {cells[0]}
    queue = deque([cells[0]])

    while queue:
        current = queue.popleft()
        for neighbor in warehouse.get_neighbors(current):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

    return len(seen) == len(cells)


def make_stress_scenario(
    rng: random.Random, case_number: int
) -> tuple[str, Warehouse, list[Agent]]:
    """Generate a connected warehouse with a relatively high robot density."""
    for _ in range(1000):
        rows = rng.randint(8, 12)
        cols = rng.randint(8, 12)

        # Random obstacles, plus occasional narrow passage obstacles.
        obstacle_probability = rng.uniform(0.08, 0.18)
        obstacles = {
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if rng.random() < obstacle_probability
        }

        # Occasionally create a partial wall to encourage bottlenecks.
        if rng.random() < 0.65:
            wall_col = rng.randint(2, cols - 3)
            gap_row = rng.randint(1, rows - 2)
            for r in range(rows):
                if r != gap_row and rng.random() < 0.75:
                    obstacles.add((r, wall_col))

        warehouse = Warehouse(rows, cols, obstacles)
        if not connected(warehouse):
            continue

        cells = open_cells(warehouse)
        if len(cells) < 16:
            continue

        # Aim for 8–12 robots, capped so unique starts and goals are possible.
        max_robots = min(12, len(cells) // 2)
        if max_robots < 8:
            continue
        robot_count = rng.randint(8, max_robots)

        starts = rng.sample(cells, robot_count)
        start_set = set(starts)
        available_goals = [cell for cell in cells if cell not in start_set]
        goals = rng.sample(available_goals, robot_count)

        agents = [
            Agent(f"R{i + 1}", starts[i], goals[i])
            for i in range(robot_count)
        ]
        for agent in agents:
            agent.validate(warehouse)

        return f"stress_{case_number:03d}", warehouse, agents

    raise RuntimeError(
        f"Could not generate stress layout {case_number} after 1000 attempts. "
        "Try a different seed or fewer random cases."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stress-test WHCA* window sizes on denser layouts."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--random-cases", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-fixed",
        action="store_true",
        help="Also run the three existing congestion scenarios.",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.random_cases < 1:
        parser.error("--random-cases must be at least 1")

    rng = random.Random(args.seed)
    scenarios: list[tuple[str, Warehouse, list[Agent]]] = []

    if args.include_fixed:
        scenarios.extend(
            (name, warehouse, agents)
            for name, (warehouse, agents) in build_congestion_scenarios().items()
        )

    for case_number in range(1, args.random_cases + 1):
        scenarios.append(make_stress_scenario(rng, case_number))

    # Save exact scenario definitions for reproducibility.
    scenario_definitions = []

    for name, warehouse, agents in scenarios:
        scenario_definitions.append(
            {
                "scenario": name,
                "rows": warehouse.rows,
                "cols": warehouse.cols,
                "obstacles": [
                    list(position)
                    for position in sorted(warehouse.obstacles)
                ],
                "agents": [
                    {
                        "agent_id": agent.agent_id,
                        "start": list(agent.start),
                        "goal": list(agent.goal),
                    }
                    for agent in agents
                ],
            }
        )

    scenario_path = (
        Path(__file__).resolve().parent
        / "mapf_whca_stress_scenarios.json"
    )

    with scenario_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": args.seed,
                "random_cases": args.random_cases,
                "runs": args.runs,
                "window_sizes": list(WINDOW_SIZES),
                "scenarios": scenario_definitions,
            },
            file,
            indent=2,
        )

    print(f"Scenario definitions saved to: {scenario_path}")

    results: list[dict[str, Any]] = []
    print("Pure WHCA* dense-layout stress test")
    print(f"Randomized layouts: {args.random_cases}")
    print(f"Runs per layout/window: {args.runs}")
    print(f"Window sizes: {WINDOW_SIZES}")
    print(f"Seed: {args.seed}")
    print(f"Total layouts: {len(scenarios)}")
    print()

    for name, warehouse, agents in scenarios:
        open_count = warehouse.rows * warehouse.cols - len(warehouse.obstacles)
        density = len(agents) / open_count if open_count else 0.0

        print("=" * 80)
        print(
            f"{name}: {warehouse.rows}x{warehouse.cols}, "
            f"robots={len(agents)}, obstacles={len(warehouse.obstacles)}, "
            f"robots/open-cells={density:.1%}"
        )

        for window_size in WINDOW_SIZES:
            planner_name = f"Pure WHCA* (window={window_size})"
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
                    "scenario": name,
                    "warehouse_size": f"{warehouse.rows}x{warehouse.cols}",
                    "obstacles": len(warehouse.obstacles),
                    "robots": len(agents),
                    "robot_open_cell_ratio": round(density, 4),
                    "window_size": window_size,
                    "runs": args.runs,
                    "seed": args.seed,
                }
            )
            results.append(result)

            print(
                f"  window={window_size:2d}: "
                f"success={result['success_runs']}/{args.runs} "
                f"({result['success_rate_pct']:.1f}%), "
                f"runtime={result['avg_runtime_s']:.4f}s, "
                f"cost={result['avg_sum_of_costs_arrival_successful']}, "
                f"makespan={result['avg_goal_arrival_makespan_successful']}"
            )
            if result["errors"]:
                print(f"    notes: {result['errors']}")

    output_path = (
        Path(__file__).resolve().parent
        / "mapf_whca_stress_experiment.csv"
    )
    fields = [
        "scenario",
        "warehouse_size",
        "obstacles",
        "robots",
        "robot_open_cell_ratio",
        "planner",
        "window_size",
        "runs",
        "seed",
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

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(results)

    print()
    print(f"Stress-test results saved to: {output_path}")
    print("This stress-test CSV is overwritten when the script is rerun.")


if __name__ == "__main__":
    main()
