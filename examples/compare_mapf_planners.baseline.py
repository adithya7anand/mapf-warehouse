r"""
Compare Pure WHCA*, CBS, and Hybrid WHCA* + CBS on the same complex warehouse.

Save this file as:
    examples/compare_mapf_planners.py

Run from the project root:
    uv run python .\examples\compare_mapf_planners.py

This script does not modify any planner files.
"""

from __future__ import annotations

import csv
import importlib
import inspect
import time
from pathlib import Path
from typing import Any

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.models import Agent, Warehouse


def build_scenario() -> tuple[Warehouse, list[Agent]]:
    obstacles = {
        # Upper-left shelves
        (1, 2), (1, 3), (1, 4),
        (2, 2), (2, 3), (2, 4),
        (3, 2), (3, 3),
        # Left-middle shelf and end cap
        (4, 1), (4, 2),
        (5, 1), (5, 2),
        (6, 1), (6, 2), (6, 3),
        # Upper-centre shelves, staggered
        (1, 6), (1, 7),
        (2, 6), (2, 7), (2, 8),
        (3, 7), (3, 8),
        # Centre-lower shelves
        (5, 5), (5, 6), (5, 7),
        (6, 5), (6, 6),
        (7, 5), (7, 6), (7, 7),
        # Upper-right shelving
        (1, 9), (1, 10),
        (2, 9), (2, 10),
        (3, 9), (3, 10), (3, 11),
        # Lower-right shelving, offset to form a chicane
        (6, 9),
        (7, 8), (7, 9),
        (8, 8), (8, 9), (8, 10),
        # Short end caps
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


def find_cbs_solver():
    """Find a likely public CBS solver function in the project's cbs module."""
    module = importlib.import_module("mapf_warehouse.algorithms.cbs")
    preferred_names = ("cbs", "conflict_based_search", "solve_cbs", "CBS")

    for name in preferred_names:
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate

    # Fallback: identify a public callable whose name includes 'cbs'.
    for name, candidate in vars(module).items():
        if not name.startswith("_") and "cbs" in name.lower() and callable(candidate):
            return candidate

    public_callables = [
        name for name, value in vars(module).items()
        if not name.startswith("_") and callable(value)
    ]
    raise RuntimeError(
        "Could not identify the CBS solver in mapf_warehouse.algorithms.cbs. "
        f"Public callables found: {public_callables}"
    )


def run_planner(name: str, planner, warehouse, agents, **kwargs) -> dict[str, Any]:
    start_time = time.perf_counter()
    error = None
    try:
        paths = planner(warehouse, agents, **kwargs)
    except (ValueError, RuntimeError, TypeError) as exc:
        paths = None
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start_time

    if not paths:
        return {
            "name": name,
            "success": False,
            "seconds": elapsed,
            "moves": None,
            "conflicts": None,
            "error": error,
        }

    conflicts = detect_conflicts(paths)
    total_moves = sum(max(0, len(path) - 1) for path in paths.values())
    expected_agents = {agent.agent_id for agent in agents}
    returned_agents = set(paths.keys())
    all_agents_present = expected_agents == returned_agents
    success = not conflicts and all_agents_present

    if not all_agents_present:
        missing = sorted(expected_agents - returned_agents)
        extra = sorted(returned_agents - expected_agents)
        error = f"Agent mismatch; missing={missing}, extra={extra}"

    return {
        "name": name,
        "success": success,
        "seconds": elapsed,
        "moves": total_moves,
        "conflicts": len(conflicts),
        "error": error,
    }


def main() -> None:
    warehouse, agents = build_scenario()
    print("MAPF planner comparison — same complex warehouse")
    print(f"Warehouse: {warehouse.rows} x {warehouse.cols}")
    print(f"Obstacles: {len(warehouse.obstacles)}")
    print(f"Robots: {len(agents)}")
    print()

    cbs_solver = find_cbs_solver()
    cbs_signature = inspect.signature(cbs_solver)
    print(f"CBS solver detected: {cbs_solver.__module__}.{cbs_solver.__name__}{cbs_signature}")
    print()

    planners = [
        ("Pure WHCA*", pure_whca_star, {"window_size": 10}),
        ("CBS", cbs_solver, {}),
        ("Hybrid WHCA* + CBS", whca_star, {"window_size": 10}),
    ]

    results = []
    for name, planner, kwargs in planners:
        # Fresh equivalent inputs for each run; the planners should not share mutated state.
        current_warehouse, current_agents = build_scenario()
        print(f"Running {name}...")
        result = run_planner(
            name, planner, current_warehouse, current_agents, **kwargs
        )
        results.append(result)
        if result["error"]:
            print(f"  Note: {result['error']}")
        print(
            f"  success={result['success']}, "
            f"time={result['seconds']:.3f}s, "
            f"total_moves={result['moves']}, "
            f"conflicts={result['conflicts']}"
        )
        print()

    print("=" * 78)
    print(f"{'Planner':<24} {'Success':<10} {'Time (s)':>10} {'Total moves':>13} {'Conflicts':>11}")
    print("-" * 78)
    for result in results:
        moves = "-" if result["moves"] is None else str(result["moves"])
        conflicts = "-" if result["conflicts"] is None else str(result["conflicts"])
        print(
            f"{result['name']:<24} "
            f"{result['success']!s:<10} "
            f"{result['seconds']:>10.3f} "
            f"{moves:>13} "
            f"{conflicts:>11}"
        )

    # Save the measured results beside this script for repeatable analysis.
    csv_path = Path(__file__).resolve().parent / "mapf_planner_benchmark.csv"
    fieldnames = [
        "name",
        "success",
        "seconds",
        "moves",
        "conflicts",
        "error",
        "warehouse_rows",
        "warehouse_cols",
        "obstacle_count",
        "agent_count",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {key: result.get(key) for key in fieldnames}
            row.update(
                {
                    "warehouse_rows": warehouse.rows,
                    "warehouse_cols": warehouse.cols,
                    "obstacle_count": len(warehouse.obstacles),
                    "agent_count": len(agents),
                }
            )
            writer.writerow(row)

    print(f"\nCSV results saved to: {csv_path}")

    failures = [result for result in results if result["error"]]
    if failures:
        print("\nNotes:")
        for result in failures:
            print(f"- {result['name']}: {result['error']}")


if __name__ == "__main__":
    main()
