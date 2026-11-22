
import statistics
import time

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.models import Agent, Warehouse


def create_scenario():
    warehouse = Warehouse(
        rows=8,
        cols=10,
        obstacles={
            (0, 4), (1, 4), (2, 4),
            (4, 4), (5, 4), (6, 4), (7, 4),
            (2, 7), (3, 7), (4, 7),
        },
    )

    agents = [
        Agent(agent_id="R1", start=(0, 0), goal=(7, 9)),
        Agent(agent_id="R2", start=(7, 0), goal=(0, 9)),
        Agent(agent_id="R3", start=(0, 9), goal=(7, 0)),
        Agent(agent_id="R4", start=(7, 9), goal=(0, 0)),
    ]

    return warehouse, agents


def run_astar(warehouse, agents):
    paths = {}
    for agent in agents:
        path = astar(warehouse, agent.start, agent.goal)
        if path is None:
            return None
        paths[agent.agent_id] = path
    return paths


def benchmark_algorithm(name, planner, warehouse, agents, runs=100):
#def benchmark_algorithm(name, planner, warehouse, agents, runs=1):
    timings = []
    successful_runs = 0
    total_moves = []
    total_conflicts = []

    for _ in range(runs):
        start_time = time.perf_counter()
        paths = planner(warehouse, agents)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        timings.append(elapsed_ms)

        if paths is None or len(paths) != len(agents):
            continue

        successful_runs += 1
        total_moves.append(
            sum(len(path) - 1 for path in paths.values())
        )
        total_conflicts.append(len(detect_conflicts(paths)))

    return {
        "name": name,
        "success": successful_runs,
        "failures": runs - successful_runs,
        "avg_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "avg_moves": (
            statistics.mean(total_moves) if total_moves else 0
        ),
        "avg_conflicts": (
            statistics.mean(total_conflicts) if total_conflicts else 0
        ),
    }


def main():
    warehouse, agents = create_scenario()

    algorithms = [
        ("A*", run_astar),
        ("Prioritized", prioritized_planning),
        ("CBS", cbs),
    ]

    results = []
    for name, planner in algorithms:
        print(f"Benchmarking {name}...")
        results.append(
            benchmark_algorithm(name, planner, warehouse, agents)
        )

    print("\nFour-Robot MAPF Benchmark — 100 Runs")
    print("=" * 82)
    print(
        f"{'Algorithm':<16}{'Success':>9}{'Failures':>10}"
        f"{'Avg ms':>12}{'Median ms':>12}"
        f"{'Avg Moves':>12}{'Avg Conflicts':>15}"
    )
    print("-" * 82)

    print("\nCBS Diagnostic Run")
    cbs(warehouse, agents, diagnostics=True)

    for result in results:
        print(
            f"{result['name']:<16}"
            f"{result['success']:>9}"
            f"{result['failures']:>10}"
            f"{result['avg_ms']:>12.3f}"
            f"{result['median_ms']:>12.3f}"
            f"{result['avg_moves']:>12.1f}"
            f"{result['avg_conflicts']:>15.2f}"
        )


if __name__ == "__main__":
    main()
