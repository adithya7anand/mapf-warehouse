
"""Evaluate risk-aware A* across reproducible synthetic warehouse scenarios."""

import csv
import random
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse

OUTPUT_DIR = Path("results/drop3g")
SEEDS = range(10)
ROWS = 10
COLS = 12
OBSTACLE_PROBABILITY = 0.15
RISK_WEIGHTS = (0.0, 1.0, 2.0, 5.0, 10.0)
HIGH_RISK_PROBABILITY = 0.25
HIGH_RISK = 0.9
LOW_RISK = 0.05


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
        "seed",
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

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        run_count = 0
        reachable_count = 0

        for seed in SEEDS:
            warehouse, start, goal, risk_map = make_scenario(seed)
            obstacle_count = len(warehouse.obstacles)

            for weight in RISK_WEIGHTS:
                for planner in ("standard_astar", "risk_aware_astar"):
                    metrics = run_planner(
                        planner,
                        warehouse,
                        start,
                        goal,
                        risk_map,
                        weight,
                    )

                    writer.writerow(
                        {
                            "seed": seed,
                            "rows": ROWS,
                            "cols": COLS,
                            "planner": planner,
                            "risk_weight": weight,
                            "found": metrics["found"],
                            "moves": metrics["moves"],
                            "cumulative_risk": metrics["cumulative_risk"],
                            "objective_cost": metrics["objective_cost"],
                            "planning_time_ms": metrics["planning_time_ms"],
                            "obstacle_count": obstacle_count,
                        }
                    )
                    run_count += 1
                    reachable_count += int(metrics["found"])

    print("Drop 3G generalization experiment completed.")
    print(f"Seeds: {len(SEEDS)}")
    print(f"Risk weights: {RISK_WEIGHTS}")
    print(f"Planner runs: {run_count}")
    print(f"Successful planner runs: {reachable_count}")
    print(f"CSV saved to: {csv_path}")
    print("Maps are synthetic; results are not real warehouse measurements.")


if __name__ == "__main__":
    main()
