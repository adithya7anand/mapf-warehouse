"""Compare all MAPF planners on the project's complex warehouse scenario.

Run from the project root:
    uv run python .\\examples\\compare_mapf_planners_all.py
    uv run python .\\examples\\compare_mapf_planners_all.py --runs 10

This is a benchmark-only script. It does not modify planner implementations.
It writes a new CSV filename so the existing benchmark CSV is preserved.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.models import Agent, Warehouse

Planner = Callable[..., dict[str, list[tuple[int, int]]] | None]


def build_scenario() -> tuple[Warehouse, list[Agent]]:
    """Return the established 10x12, five-robot complex warehouse scenario."""
    obstacles = {
        (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3),
        (4, 1), (4, 2), (5, 1), (5, 2), (6, 1), (6, 2), (6, 3),
        (1, 6), (1, 7), (2, 6), (2, 7), (2, 8), (3, 7), (3, 8),
        (5, 5), (5, 6), (5, 7), (6, 5), (6, 6), (7, 5), (7, 6), (7, 7),
        (1, 9), (1, 10), (2, 9), (2, 10), (3, 9), (3, 10), (3, 11),
        (6, 9), (7, 8), (7, 9), (8, 8), (8, 9), (8, 10),
        (0, 3), (8, 3), (9, 8),
    }
    warehouse = Warehouse(rows=10, cols=12, obstacles=obstacles)
    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(9, 11)),
        Agent(agent_id="R2", start=(9, 0), goal=(0, 11)),
        Agent(agent_id="R3", start=(0, 11), goal=(9, 0)),
        Agent(agent_id="R4", start=(9, 11), goal=(0, 0)),
        Agent(agent_id="R5", start=(0, 5), goal=(9, 6)),
    ]
    return warehouse, agents


def run_independent_astar(
    warehouse: Warehouse, agents: list[Agent]
) -> dict[str, list[tuple[int, int]]] | None:
    """Run single-agent A* independently for each robot (not joint planning)."""
    paths: dict[str, list[tuple[int, int]]] = {}
    for agent in agents:
        path = astar(warehouse, agent.start, agent.goal)
        if path is None:
            return None
        paths[agent.agent_id] = path
    return paths


def validate_solution(
    paths: Any, warehouse: Warehouse, agents: list[Agent]
) -> tuple[bool, str | None, int | None]:
    """Validate agent coverage, endpoints, traversability, moves and conflicts."""
    if not isinstance(paths, dict) or not paths:
        return False, "Planner returned no paths", None

    expected = {agent.agent_id: agent for agent in agents}
    actual = set(paths)
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        return False, f"Agent mismatch: missing={missing}, extra={extra}", None

    for agent_id, agent in expected.items():
        path = paths[agent_id]
        if not isinstance(path, (list, tuple)) or not path:
            return False, f"Path for {agent_id} is empty or malformed", None
        if path[0] != agent.start:
            return False, f"{agent_id} path starts at {path[0]}, expected {agent.start}", None
        if path[-1] != agent.goal:
            return False, f"{agent_id} path ends at {path[-1]}, expected {agent.goal}", None

        for timestep, position in enumerate(path):
            if (
                not isinstance(position, (tuple, list))
                or len(position) != 2
                or not all(isinstance(value, int) for value in position)
            ):
                return False, f"Malformed position for {agent_id} at t={timestep}", None
            pos = (position[0], position[1])
            if not warehouse.is_valid(pos):
                return False, f"Invalid or blocked cell {pos} for {agent_id}", None

        for current, nxt in pairwise(path):
            distance = abs(current[0] - nxt[0]) + abs(current[1] - nxt[1])
            if distance not in (0, 1):
                return False, f"Illegal move for {agent_id}: {current} -> {nxt}", None

    try:
        conflicts = detect_conflicts(paths)
    except (TypeError, ValueError, IndexError) as exc:
        return False, f"Conflict detection failed: {type(exc).__name__}: {exc}", None

    if conflicts:
        return False, f"Detected {len(conflicts)} conflict(s)", len(conflicts)
    return True, None, 0


def planner_definitions() -> list[tuple[str, Planner, dict[str, Any]]]:
    """Return each existing planner with its supported public parameters."""
    return [
        ("A* (independent)", run_independent_astar, {}),
        ("Prioritized Planning", prioritized_planning, {}),
        ("CBS", cbs, {}),
        ("ECBS (weight=1.5)", ecbs, {"weight": 1.5}),
        ("PBS", pbs, {}),
        ("Pure WHCA* (window=10)", pure_whca_star, {"window_size": 10}),
        ("Hybrid WHCA* + CBS (window=10)", whca_star, {"window_size": 10}),
    ]


def benchmark_one(
    name: str,
    planner: Planner,
    kwargs: dict[str, Any],
    runs: int,
) -> dict[str, Any]:
    runtimes: list[float] = []
    successful_moves: list[int] = []
    successful_makespans: list[int] = []
    conflict_counts: list[int] = []
    errors: list[str] = []
    successes = 0

    for run_number in range(1, runs + 1):
        warehouse, agents = build_scenario()
        started = time.perf_counter()
        try:
            paths = planner(warehouse, agents, **kwargs)
            error = None
        except Exception as exc:  # noqa: BLE001
            paths = None
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        runtimes.append(elapsed)

        valid, validation_error, conflicts = validate_solution(paths, warehouse, agents)
        if valid:
            successes += 1
            successful_moves.append(sum(len(path) - 1 for path in paths.values()))
            successful_makespans.append(max(len(path) - 1 for path in paths.values()))
            conflict_counts.append(0)
        else:
            conflict_counts.append(conflicts if conflicts is not None else -1)
            message = error or validation_error or "Unknown validation failure"
            errors.append(f"run {run_number}: {message}")

    return {
        "planner": name,
        "runs": runs,
        "success_runs": successes,
        "failures": runs - successes,
        "success_rate_pct": round(successes * 100 / runs, 2),
        "avg_runtime_s": statistics.mean(runtimes),
        "median_runtime_s": statistics.median(runtimes),
        "avg_total_moves_successful": statistics.mean(successful_moves) if successful_moves else None,
        "avg_makespan_successful": statistics.mean(successful_makespans) if successful_makespans else None,
        "avg_conflicts_successful": 0 if successes else None,
        "errors": " | ".join(errors[:5]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all seven MAPF planners.")
    parser.add_argument("--runs", type=int, default=3, help="Runs per planner (default: 3).")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    warehouse, agents = build_scenario()
    print("MAPF planner comparison — unified complex warehouse")
    print(f"Warehouse: {warehouse.rows} x {warehouse.cols}")
    print(f"Obstacles: {len(warehouse.obstacles)} | Robots: {len(agents)} | Runs/planner: {args.runs}")
    print("Validation: exact agent set, endpoints, legal moves, free cells, vertex/edge conflicts")
    print("Note: A* is run independently per agent and is expected to be conflict-unaware.")
    print()

    results = []
    for name, planner, kwargs in planner_definitions():
        print(f"Benchmarking {name}...")
        result = benchmark_one(name, planner, kwargs, args.runs)
        results.append(result)
        print(
            f"  success={result['success_runs']}/{args.runs} "
            f"({result['success_rate_pct']:.1f}%), "
            f"avg_runtime={result['avg_runtime_s']:.4f}s, "
            f"avg_moves={result['avg_total_moves_successful']}, "
            f"avg_makespan={result['avg_makespan_successful']}"
        )
        if result["errors"]:
            print(f"  notes: {result['errors']}")

    print("\n" + "=" * 116)
    print(f"{'Planner':<31} {'Success':>9} {'Failures':>9} {'Success %':>10} {'Avg ms':>10} {'Median ms':>11} {'Avg moves':>11} {'Makespan':>10}")
    print("-" * 116)
    for row in results:
        avg_moves = "N/A" if row["avg_total_moves_successful"] is None else f"{row['avg_total_moves_successful']:.1f}"
        makespan = "N/A" if row["avg_makespan_successful"] is None else f"{row['avg_makespan_successful']:.1f}"
        print(
            f"{row['planner']:<31} {row['success_runs']:>9} {row['failures']:>9} "
            f"{row['success_rate_pct']:>9.1f}% {row['avg_runtime_s'] * 1000:>10.3f} "
            f"{row['median_runtime_s'] * 1000:>11.3f} {avg_moves:>11} {makespan:>10}"
        )

    csv_path = Path(__file__).resolve().parent / "mapf_planner_benchmark_all_planners.csv"
    fieldnames = list(results[0])
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved to: {csv_path}")
    print("Existing mapf_planner_benchmark.csv was not overwritten.")


if __name__ == "__main__":
    main()
