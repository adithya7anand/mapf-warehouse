import statistics
import time
from itertools import pairwise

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


def is_valid_solution(paths, warehouse, agents):
    """Check agent coverage, endpoints, legal moves, obstacles, and conflicts."""
    if paths is None:
        return False

    expected_agents = {agent.agent_id: agent for agent in agents}
    if set(paths) != set(expected_agents):
        return False

    for agent_id, agent in expected_agents.items():
        path = paths.get(agent_id)
        if not path or path[0] != agent.start or path[-1] != agent.goal:
            return False

        for row, col in path:
            if not (0 <= row < warehouse.rows and 0 <= col < warehouse.cols):
                return False
            if (row, col) in warehouse.obstacles:
                return False

        for current, nxt in pairwise(path):
            distance = abs(current[0] - nxt[0]) + abs(current[1] - nxt[1])
            # Waiting in place is allowed; otherwise the agent must move one cell.
            if distance not in (0, 1):
                return False

    return not detect_conflicts(paths)


def benchmark_algorithm(name, planner, warehouse, agents, runs=100):
    timings = []
    successful_runs = 0
    invalid_runs = 0
    total_moves = []

    for _ in range(runs):
        start_time = time.perf_counter()
        paths = planner(warehouse, agents)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        timings.append(elapsed_ms)

        if paths is None:
            continue

        if not is_valid_solution(paths, warehouse, agents):
            invalid_runs += 1
            continue

        successful_runs += 1
        total_moves.append(sum(len(path) - 1 for path in paths.values()))

    return {
        "name": name,
        "success": successful_runs,
        "failures": runs - successful_runs,
        "invalid_runs": invalid_runs,
        "avg_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "avg_moves": statistics.mean(total_moves) if total_moves else None,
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
        f"{'Invalid':>10}{'Avg ms':>12}{'Median ms':>12}"
        f"{'Avg Moves':>12}"
    )
    print("-" * 79)

    print("\nCBS Diagnostic Run")
    cbs(warehouse, agents, diagnostics=True)

    for result in results:
        print(
            f"{result['name']:<16}"
            f"{result['success']:>9}"
            f"{result['failures']:>10}"
            f"{result['invalid_runs']:>10}"
            f"{result['avg_ms']:>12.3f}"
            f"{result['median_ms']:>12.3f}"
            f"{result['avg_moves'] if result['avg_moves'] is not None else 'N/A':>12}"
        )


if __name__ == "__main__":
    main()
