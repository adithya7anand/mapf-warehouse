
"""Evaluate risk-aware A* across reproducible synthetic warehouse scenarios."""

import csv
import random
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse

OUTPUT_DIR = Path("results/drop3g_v2")
SEEDS = range(1000)
TARGET_SCENARIOS = 10
ROWS = 10
COLS = 12
OBSTACLE_PROBABILITY = 0.15
RISK_WEIGHTS = (0.0, 1.0, 2.0, 5.0, 10.0)
HIGH_RISK_PROBABILITY = 0.25
HIGH_RISK = 0.9
LOW_RISK = 0.05


from collections import deque


def is_goal_reachable(warehouse, start, goal):
    """Return whether goal is reachable from start using four-way movement."""
    queue = deque([start])
    visited = {start}
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))

    while queue:
        row, col = queue.popleft()

        if (row, col) == goal:
            return True

        for dr, dc in directions:
            neighbour = (row + dr, col + dc)

            if (
                0 <= neighbour[0] < warehouse.rows
                and 0 <= neighbour[1] < warehouse.cols
                and neighbour not in warehouse.obstacles
                and neighbour not in visited
            ):
                visited.add(neighbour)
                queue.append(neighbour)

    return False


def make_scenario(seed):
    """Build one reproducible warehouse and risk map."""
    rng = random.Random(seed)
    obstacles = {
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
        if rng.random() < OBSTACLE_PROBABILITY
    }

    start = (0, 0)
    goal = (ROWS - 1, COLS - 1)
    obstacles.discard(start)
    obstacles.discard(goal)

    risk_map = {
        (r, c): (
            HIGH_RISK
            if rng.random() < HIGH_RISK_PROBABILITY
            else LOW_RISK
        )
        for r in range(ROWS)
        for c in range(COLS)
        if (r, c) not in obstacles
    }

    warehouse = Warehouse(
        rows=ROWS,
        cols=COLS,
        obstacles=obstacles,
    )
    return warehouse, start, goal, risk_map


def path_risk(path, risk_map):
    """Sum destination-cell risk, excluding the starting cell."""
    return sum(risk_map[position] for position in path[1:])


def run_planner(planner, warehouse, start, goal, risk_map, weight):
    """Run a planner and calculate comparable path metrics."""
    started = time.perf_counter()

    if planner == "standard_astar":
        path = astar(warehouse, start, goal)
    else:
        path = risk_aware_astar(
            warehouse,
            start,
            goal,
            risk_at=lambda position: risk_map[position],
            risk_weight=weight,
        )

    elapsed_ms = (time.perf_counter() - started) * 1000

    if path is None:
        return {
            "found": False,
            "moves": "",
            "cumulative_risk": "",
            "objective_cost": "",
            "planning_time_ms": round(elapsed_ms, 4),
        }

    moves = len(path) - 1
    cumulative_risk = path_risk(path, risk_map)

    return {
        "found": True,
        "moves": moves,
        "cumulative_risk": round(cumulative_risk, 6),
        "objective_cost": round(moves + weight * cumulative_risk, 6),
        "planning_time_ms": round(elapsed_ms, 4),
    }



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "generalization_comparison.csv"

    fields = [
        "scenario_id",
        "generation_seed",
        "rows",
        "cols",
        "planner",
        "risk_weight",
        "found",
        "moves",
        "cumulative_risk",
        "objective_cost",
        "planning_time_ms",
        "obstacle_count",
    ]

    accepted = []
    rejected_seeds = []

    for seed in SEEDS:
        warehouse, start, goal, risk_map = make_scenario(seed)

        if is_goal_reachable(warehouse, start, goal):
            accepted.append((seed, warehouse, start, goal, risk_map))
        else:
            rejected_seeds.append(seed)

        if len(accepted) == TARGET_SCENARIOS:
            break

    if len(accepted) < TARGET_SCENARIOS:
        raise RuntimeError(
            f"Only found {len(accepted)} reachable scenarios after "
            f"testing {len(accepted) + len(rejected_seeds)} candidates."
        )

    run_count = 0
    reachable_count = 0

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for scenario_id, item in enumerate(accepted):
            seed, warehouse, start, goal, risk_map = item

            for weight in RISK_WEIGHTS:
                for planner in ("standard_astar", "risk_aware_astar"):
                    metrics = run_planner(
                        planner, warehouse, start, goal, risk_map, weight
                    )

                    writer.writerow({
                        "scenario_id": scenario_id,
                        "generation_seed": seed,
                        "rows": ROWS,
                        "cols": COLS,
                        "planner": planner,
                        "risk_weight": weight,
                        "found": metrics["found"],
                        "moves": metrics["moves"],
                        "cumulative_risk": metrics["cumulative_risk"],
                        "objective_cost": metrics["objective_cost"],
                        "planning_time_ms": metrics["planning_time_ms"],
                        "obstacle_count": len(warehouse.obstacles),
                    })

                    run_count += 1
                    reachable_count += int(metrics["found"])

    total_candidates = len(accepted) + len(rejected_seeds)

    print("Drop 3G v2 generalization experiment completed.")
    print(f"Candidate maps tested: {total_candidates}")
    print(f"Reachable scenarios accepted: {len(accepted)}")
    print(f"Disconnected scenarios rejected: {len(rejected_seeds)}")
    print(f"Rejected seeds: {rejected_seeds}")
    print(f"Planner runs: {run_count}")
    print(f"Successful planner runs: {reachable_count}")
    print(f"CSV saved to: {csv_path}")
    print("Maps are synthetic; results are not real warehouse measurements.")


if __name__ == "__main__":
    main()
