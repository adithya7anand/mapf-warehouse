import statistics
import time

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.models import Agent, Warehouse


def create_scenario():
    warehouse = Warehouse(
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

    agents = [
        Agent(agent_id="R1", start=(2, 0), goal=(2, 7)),
        Agent(agent_id="R2", start=(2, 7), goal=(2, 0)),
    ]

    return warehouse, agents


def evaluate_algorithm(name, planner, warehouse, agents):
    start_time = time.perf_counter()

    paths = planner(warehouse, agents)

    elapsed_time = (time.perf_counter() - start_time) * 1000

    if paths is None:
        return {
            "algorithm": name,
            "status": "No solution",
            "planning_time_ms": round(elapsed_time, 3),
            "total_path_length": None,
            "conflicts": None,
        }

    if name == "A*":
        path_map = paths
    else:
        path_map = paths

    total_path_length = sum(len(path) - 1 for path in path_map.values())
    conflicts = detect_conflicts(path_map)

    return {
        "algorithm": name,
        "status": "Success" if len(conflicts) == 0 else "Conflicts found",
        "planning_time_ms": round(elapsed_time, 3),
        "total_path_length": total_path_length,
        "conflicts": len(conflicts),
    }


def benchmark_algorithm(name, planner, warehouse, agents, runs=100):
    planning_times = []
    path_lengths = []
    conflict_counts = []
    failures = 0

    for _ in range(runs):
        start_time = time.perf_counter()

        paths = planner(warehouse, agents.copy())

        elapsed_time = (time.perf_counter() - start_time) * 1000
        planning_times.append(elapsed_time)

        if paths is None:
            failures += 1
            continue

        total_path_length = sum(len(path) - 1 for path in paths.values())
        conflicts = detect_conflicts(paths)

        path_lengths.append(total_path_length)
        conflict_counts.append(len(conflicts))

    successful_runs = runs - failures

    return {
        "algorithm": name,
        "runs": runs,
        "successes": successful_runs,
        "failures": failures,
        "avg_time_ms": statistics.mean(planning_times),
        "median_time_ms": statistics.median(planning_times),
        "min_time_ms": min(planning_times),
        "max_time_ms": max(planning_times),
        "avg_path_length": (statistics.mean(path_lengths) if path_lengths else None),
        "avg_conflicts": (
            statistics.mean(conflict_counts) if conflict_counts else None
        ),
    }


def run_astar(warehouse, agents):
    paths = {}

    for agent in agents:
        path = astar(warehouse, agent.start, agent.goal)

        if path is None:
            return None

        paths[agent.agent_id] = path

    return paths


def main():
    warehouse, agents = create_scenario()

    planners = [
        ("A*", run_astar),
        ("Prioritized", prioritized_planning),
        ("CBS", cbs),
    ]

    results = []

    for name, planner in planners:
        print(f"Benchmarking {name}...")

        result = benchmark_algorithm(
            name,
            planner,
            warehouse,
            agents,
            runs=100,
        )
        results.append(result)

    print("\nMAPF Algorithm Benchmark — 100 Runs")
    print("=" * 115)

    print(
        f"{'Algorithm':<15}"
        f"{'Success':>10}"
        f"{'Failures':>10}"
        f"{'Avg ms':>12}"
        f"{'Median ms':>12}"
        f"{'Min ms':>12}"
        f"{'Max ms':>12}"
        f"{'Avg Moves':>12}"
        f"{'Avg Conflicts':>14}"
    )

    print("-" * 115)

    for result in results:
        avg_moves = result["avg_path_length"]
        avg_conflicts = result["avg_conflicts"]

        print(
            f"{result['algorithm']:<15}"
            f"{result['successes']:>10}"
            f"{result['failures']:>10}"
            f"{result['avg_time_ms']:>12.3f}"
            f"{result['median_time_ms']:>12.3f}"
            f"{result['min_time_ms']:>12.3f}"
            f"{result['max_time_ms']:>12.3f}"
            f"{avg_moves if avg_moves is not None else 'N/A':>12}"
            f"{avg_conflicts if avg_conflicts is not None else 'N/A':>14}"
        )


if __name__ == "__main__":
    main()
