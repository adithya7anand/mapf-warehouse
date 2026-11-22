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



def build_scenarios() -> dict[str, tuple[Warehouse, list[Agent]]]:
    """Return five existing warehouse scenarios for planner comparison."""

    small = Warehouse(
        rows=6,
        cols=8,
        obstacles={
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        },
    )
    small_agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(5, 7)),
        Agent(agent_id="R2", start=(5, 0), goal=(0, 7)),
        Agent(agent_id="R3", start=(0, 7), goal=(5, 0)),
    ]

    corridor = Warehouse(
        rows=6,
        cols=8,
        obstacles={
            (0, 3),
            (1, 3),
            (3, 3),
            (4, 3),
            (5, 3),
        },
    )
    corridor_agents = [
        Agent(agent_id="R1", start=(2, 0), goal=(2, 7)),
        Agent(agent_id="R2", start=(2, 7), goal=(2, 0)),
    ]

    medium = Warehouse(
        rows=10,
        cols=12,
        obstacles={
            (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3),
            (5, 2), (5, 3), (6, 2), (6, 3), (7, 2), (7, 3),
            (0, 5), (0, 6), (1, 5), (1, 6), (2, 5), (2, 6),
            (4, 5), (4, 6), (5, 5), (5, 6), (6, 5), (6, 6),
            (8, 5), (8, 6), (9, 5), (9, 6),
            (1, 8), (1, 9), (2, 8), (2, 9), (3, 8), (3, 9),
            (5, 8), (5, 9), (6, 8), (6, 9), (7, 8), (7, 9),
        },
    )
    medium_agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(9, 11)),
        Agent(agent_id="R2", start=(9, 0), goal=(0, 11)),
        Agent(agent_id="R3", start=(0, 11), goal=(9, 0)),
        Agent(agent_id="R4", start=(9, 11), goal=(0, 0)),
    ]

    complex_warehouse, complex_agents = build_complex_scenario()

    four_robot = Warehouse(
        rows=8,
        cols=10,
        obstacles={
            (0, 4), (1, 4), (2, 4),
            (4, 4), (5, 4), (6, 4), (7, 4),
            (2, 7), (3, 7), (4, 7),
        },
    )
    four_robot_agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(7, 9)),
        Agent(agent_id="R2", start=(7, 0), goal=(0, 9)),
        Agent(agent_id="R3", start=(0, 9), goal=(7, 0)),
        Agent(agent_id="R4", start=(7, 9), goal=(0, 0)),
    ]

    return {
        "small": (small, small_agents),
        "corridor": (corridor, corridor_agents),
        "medium": (medium, medium_agents),
        "complex": (complex_warehouse, complex_agents),
        "four_robot": (four_robot, four_robot_agents),
    }


def build_complex_scenario() -> tuple[Warehouse, list[Agent]]:
    """Return the established 10x12, five-robot complex warehouse."""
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
    warehouse: Warehouse,
    agents: list[Agent],
    runs: int,
) -> dict[str, Any]:
    runtimes: list[float] = []
    successful_moves: list[int] = []
    successful_makespans: list[int] = []
    successful_physical_moves: list[int] = []
    successful_arrival_costs: list[int] = []
    successful_arrival_makespans: list[int] = []
    successful_waits: list[int] = []
    successful_pre_goal_waits: list[int] = []
    successful_post_goal_padding: list[int] = []
    conflict_counts: list[int] = []
    errors: list[str] = []
    successes = 0

    for run_number in range(1, runs + 1):
        started = time.perf_counter()
        try:
            paths = planner(warehouse, agents, **kwargs)
            error = None
        except Exception as exc:  # noqa: BLE001
            paths = None
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.perf_counter() - started
        runtimes.append(elapsed)

        valid, validation_error, conflicts = validate_solution(
            paths, warehouse, agents
        )
        if valid:
            successes += 1
            # Legacy path-duration metrics: include all wait transitions.
            successful_moves.append(
                sum(len(path) - 1 for path in paths.values())
            )
            successful_makespans.append(
                max(len(path) - 1 for path in paths.values())
            )

            # First timestep at which each agent reaches its goal.
            arrival_times = {
                agent.agent_id: next(
                    timestep
                    for timestep, position in enumerate(
                        paths[agent.agent_id]
                    )
                    if tuple(position) == agent.goal
                )
                for agent in agents
            }

            successful_arrival_costs.append(sum(arrival_times.values()))
            successful_arrival_makespans.append(max(arrival_times.values()))

            # Count actual position changes and stationary transitions.
            successful_physical_moves.append(
                sum(
                    1
                    for path in paths.values()
                    for current, nxt in pairwise(path)
                    if current != nxt
                )
            )
            successful_waits.append(
                sum(
                    1
                    for path in paths.values()
                    for current, nxt in pairwise(path)
                    if current == nxt
                )
            )

            # Separate waits before first goal arrival from post-goal padding.
            pre_goal_waits = 0
            post_goal_padding = 0
            for agent in agents:
                path = paths[agent.agent_id]
                arrival_time = arrival_times[agent.agent_id]

                for timestep, (current, nxt) in enumerate(pairwise(path)):
                    if current != nxt:
                        continue

                    if timestep < arrival_time:
                        pre_goal_waits += 1
                    elif current == agent.goal and nxt == agent.goal:
                        post_goal_padding += 1

            successful_pre_goal_waits.append(pre_goal_waits)
            successful_post_goal_padding.append(post_goal_padding)

            conflict_counts.append(0)
        else:
            conflict_counts.append(
                conflicts if conflicts is not None else -1
            )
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
        "avg_total_moves_successful": (
            statistics.mean(successful_moves) if successful_moves else None
        ),
        "avg_makespan_successful": (
            statistics.mean(successful_makespans)
            if successful_makespans
            else None
        ),
        "avg_sum_of_costs_arrival_successful": (
            statistics.mean(successful_arrival_costs)
            if successful_arrival_costs
            else None
        ),
        "avg_goal_arrival_makespan_successful": (
            statistics.mean(successful_arrival_makespans)
            if successful_arrival_makespans
            else None
        ),
        "avg_physical_moves_successful": (
            statistics.mean(successful_physical_moves)
            if successful_physical_moves
            else None
        ),
        "avg_wait_transitions_successful": (
            statistics.mean(successful_waits)
            if successful_waits
            else None
        ),
        "avg_pre_goal_waits_successful": (
            statistics.mean(successful_pre_goal_waits)
            if successful_pre_goal_waits
            else None
        ),
        "avg_post_goal_padding_successful": (
            statistics.mean(successful_post_goal_padding)
            if successful_post_goal_padding
            else None
        ),
        "avg_conflicts_successful": 0 if successes else None,
        "errors": " | ".join(errors[:5]),
    }




def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark all seven MAPF planners across five scenarios."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Runs per planner per scenario (default: 3).",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    scenarios = build_scenarios()
    results = []

    print("MAPF planner comparison — multi-scenario benchmark")
    print(f"Scenarios: {len(scenarios)} | Planners: {len(planner_definitions())}")
    print(f"Runs per planner per scenario: {args.runs}")
    print(
        "Validation: exact agent set, endpoints, legal moves, free cells, "
        "vertex/edge conflicts"
    )
    print("Note: A* runs independently per agent and is conflict-unaware.")
    print()

    for scenario_name, (warehouse, agents) in scenarios.items():
        print("=" * 80)
        print(f"Scenario: {scenario_name}")
        print(
            f"Warehouse: {warehouse.rows} x {warehouse.cols} | "
            f"Obstacles: {len(warehouse.obstacles)} | Robots: {len(agents)}"
        )
        print("-" * 80)

        for name, planner, kwargs in planner_definitions():
            print(f"Benchmarking {name}...")
            result = benchmark_one(
                name,
                planner,
                kwargs,
                warehouse,
                agents,
                args.runs,
            )
            result["scenario"] = scenario_name
            result["warehouse_size"] = (
                f"{warehouse.rows}x{warehouse.cols}"
            )
            result["obstacles"] = len(warehouse.obstacles)
            result["robots"] = len(agents)
            result["runs"] = args.runs
            results.append(result)

            arrival_cost = result["avg_sum_of_costs_arrival_successful"]
            arrival_makespan = result["avg_goal_arrival_makespan_successful"]
            physical_moves = result["avg_physical_moves_successful"]
            pre_goal_waits = result["avg_pre_goal_waits_successful"]

            print(
                f"  success={result['success_runs']}/{args.runs} "
                f"({result['success_rate_pct']:.1f}%), "
                f"avg_runtime={result['avg_runtime_s']:.4f}s, "
                f"arrival_cost={arrival_cost}, "
                f"arrival_makespan={arrival_makespan}, "
                f"physical_moves={physical_moves}, "
                f"pre_goal_waits={pre_goal_waits}"
            )
            if result["errors"]:
                print(f"  notes: {result['errors']}")

    print("\n" + "=" * 120)
    print(
        f"{'Scenario':<14} {'Planner':<31} {'Success':>9} "
        f"{'Success %':>9} {'Avg ms':>10} {'Arrival cost':>13} "
        f"{'Arrival span':>13} {'Moves':>8} {'Pre-goal waits':>15}"
    )
    print("-" * 140)

    for row in results:
        arrival_cost = row["avg_sum_of_costs_arrival_successful"]
        arrival_makespan = row["avg_goal_arrival_makespan_successful"]
        physical_moves = row["avg_physical_moves_successful"]
        pre_goal_waits = row["avg_pre_goal_waits_successful"]

        arrival_cost_text = "N/A" if arrival_cost is None else f"{arrival_cost:.1f}"
        arrival_makespan_text = (
            "N/A" if arrival_makespan is None else f"{arrival_makespan:.1f}"
        )
        physical_moves_text = (
            "N/A" if physical_moves is None else f"{physical_moves:.1f}"
        )
        pre_goal_waits_text = (
            "N/A" if pre_goal_waits is None else f"{pre_goal_waits:.1f}"
        )

        print(
            f"{row['scenario']:<14} {row['planner']:<31} "
            f"{row['success_runs']:>4}/{row['runs']: <4} "
            f"{row['success_rate_pct']:>8.1f}% "
            f"{row['avg_runtime_s'] * 1000:>10.3f} "
            f"{arrival_cost_text:>13} "
            f"{arrival_makespan_text:>13} "
            f"{physical_moves_text:>8} "
            f"{pre_goal_waits_text:>15}"
        )

    csv_path = (
        Path(__file__).resolve().parent
        / "mapf_planner_benchmark_multi_scenario.csv"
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
        "avg_total_moves_successful",
        "avg_makespan_successful",
        "avg_conflicts_successful",
        "avg_sum_of_costs_arrival_successful",
        "avg_goal_arrival_makespan_successful",
        "avg_physical_moves_successful",
        "avg_wait_transitions_successful",
        "avg_pre_goal_waits_successful",
        "avg_post_goal_padding_successful",
        "errors",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved to: {csv_path}")
    print("Note: the CSV at this path is overwritten on each run.")


if __name__ == "__main__":
    main()
