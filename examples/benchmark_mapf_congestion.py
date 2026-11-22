
"""Benchmark MAPF planners on congested warehouse layouts.

Run from the project root:
    uv run python .\\examples\\benchmark_mapf_congestion.py
    uv run python .\\examples\\benchmark_mapf_congestion.py --runs 3
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path
from typing import Any

from compare_mapf_planners_multi_scenario import (
    benchmark_one,
    planner_definitions,
)

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse

CBS_NODE_LIMIT = 1_000


def is_reachable(
    warehouse: Warehouse, start: tuple[int, int], goal: tuple[int, int]
) -> bool:
    """Check static grid connectivity using breadth-first search."""
    queue = deque([start])
    visited = {start}

    while queue:
        current = queue.popleft()
        if current == goal:
            return True

        for neighbor in warehouse.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return False


def validate_scenario(
    name: str, warehouse: Warehouse, agents: list[Agent]
) -> None:
    """Fail early if scenario positions or static routes are invalid."""
    if len({agent.agent_id for agent in agents}) != len(agents):
        raise ValueError(f"{name}: duplicate agent IDs")

    if len({agent.start for agent in agents}) != len(agents):
        raise ValueError(f"{name}: duplicate start positions")

    if len({agent.goal for agent in agents}) != len(agents):
        raise ValueError(f"{name}: duplicate goal positions")

    for agent in agents:
        agent.validate(warehouse)
        if not is_reachable(warehouse, agent.start, agent.goal):
            raise ValueError(
                f"{name}: {agent.agent_id} has no static route "
                f"from {agent.start} to {agent.goal}"
            )


def build_congestion_scenarios(
) -> dict[str, tuple[Warehouse, list[Agent]]]:
    """Create three deterministic layouts with increasing congestion."""

    # Scenario A: a horizontal wall with a two-cell crossing.
    rows, cols = 7, 11
    obstacles = {
        (3, col) for col in range(cols) if col not in (5, 6)
    }
    warehouse = Warehouse(rows, cols, obstacles)
    agents = [
        Agent("R1", (0, 1), (6, 9)),
        Agent("R2", (0, 3), (6, 7)),
        Agent("R3", (0, 5), (6, 5)),
        Agent("R4", (0, 7), (6, 3)),
        Agent("R5", (0, 9), (6, 1)),
    ]

    # Scenario B: storage shelves with periodic cross-aisle openings.
    rows, cols = 10, 12
    shelf_columns = (3, 6, 9)
    obstacles = {
        (row, col)
        for col in shelf_columns
        for row in range(1, 9)
        if row not in (4, 7)
    }
    warehouse_b = Warehouse(rows, cols, obstacles)
    agents_b = [
        Agent("R1", (9, 0), (0, 11)),
        Agent("R2", (9, 2), (0, 8)),
        Agent("R3", (9, 4), (0, 5)),
        Agent("R4", (9, 7), (0, 2)),
        Agent("R5", (9, 11), (0, 0)),
        Agent("R6", (8, 1), (1, 10)),
    ]

    # Scenario C: a single-cell bottleneck between two open regions.
    rows, cols = 9, 11
    obstacles = {
        (4, col) for col in range(cols) if col != 5
    }
    warehouse_c = Warehouse(rows, cols, obstacles)
    agents_c = [
        Agent("R1", (0, 1), (8, 9)),
        Agent("R2", (0, 3), (8, 7)),
        Agent("R3", (0, 5), (8, 5)),
        Agent("R4", (0, 7), (8, 3)),
        Agent("R5", (0, 9), (8, 1)),
        Agent("R6", (8, 0), (0, 10)),
    ]

    scenarios = {
        "narrow_corridor": (warehouse, agents),
        "storage_aisles": (warehouse_b, agents_b),
        "single_cell_bottleneck": (warehouse_c, agents_c),
    }

    for name, (scenario_warehouse, scenario_agents) in scenarios.items():
        validate_scenario(name, scenario_warehouse, scenario_agents)

    return scenarios


def congestion_planners(
    whca_window: int = 10,
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Select planners that can be benchmarked with bounded CBS search."""
    selected = []

    for name, planner, kwargs in planner_definitions():
        if name == "A* (independent)" or name == "Prioritized Planning":
            selected.append((name, planner, kwargs))
        elif name == "CBS":
            selected.append(
                (
                    f"CBS (max {CBS_NODE_LIMIT} nodes)",
                    cbs,
                    {"max_high_level_nodes": CBS_NODE_LIMIT},
                )
            )
        elif name == "ECBS (weight=1.5)":
            selected.append((name, ecbs, {"weight": 1.5}))
        elif name == "PBS":
            selected.append((name, pbs, kwargs))
        elif name == "Pure WHCA* (window=10)":
            selected.append(
                (
                    f"Pure WHCA* (window={whca_window})",
                    pure_whca_star,
                    {"window_size": whca_window},
                )
            )

    # The hybrid planner is intentionally excluded because its internal
    # CBS fallback does not expose the node limit used by this benchmark.
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark MAPF planners on congested layouts."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Runs per planner and scenario (default: 1).",
    )
    parser.add_argument(
        "--whca-window",
        type=int,
        default=10,
        help="Pure WHCA* planning window size (default: 10).",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.whca_window < 1:
        parser.error("--whca-window must be at least 1")

    scenarios = build_congestion_scenarios()
    planners = congestion_planners(args.whca_window)
    results: list[dict[str, Any]] = []

    print("MAPF congestion benchmark")
    print(f"Runs per planner/scenario: {args.runs}")
    print(f"Pure WHCA* window size: {args.whca_window}")
    print(f"Standalone CBS node limit: {CBS_NODE_LIMIT}")
    print("Static reachability checks: passed")
    print("Note: CBS limit exhaustion does not prove unsolvability.")
    print("Note: hybrid WHCA* is excluded because its CBS fallback is unbounded.")
    print()

    for scenario_name, (warehouse, agents) in scenarios.items():
        print("=" * 80)
        print(
            f"{scenario_name}: {warehouse.rows}x{warehouse.cols}, "
            f"{len(agents)} robots, {len(warehouse.obstacles)} obstacles"
        )

        for planner_name, planner, kwargs in planners:
            print(f"  Running {planner_name}...")
            result = benchmark_one(
                planner_name,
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
        / "mapf_planner_congestion_benchmark.csv"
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
    print(f"Congestion results saved to: {csv_path}")
    print("Note: this CSV is overwritten on each run.")


if __name__ == "__main__":
    main()
