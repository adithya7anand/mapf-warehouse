"""Compare standard and risk-aware Pure WHCA* on fixed congestion scenarios.

Run from the project root:
    uv run python examples/benchmark_risk_aware_whca.py --runs 3

Writes only to examples/results_risk_aware_whca/ and does not modify
existing benchmark scripts or result files. The risk map is synthetic.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from itertools import pairwise
from pathlib import Path

from benchmark_mapf_congestion import build_congestion_scenarios
from compare_mapf_planners_multi_scenario import validate_solution

from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star

RISK_WEIGHTS = (1.0, 2.0, 5.0)


def make_synthetic_risk_map(warehouse):
    """Assign 0.9 risk to a central band and 0.05 elsewhere."""
    risks = {}
    middle_row = (warehouse.rows - 1) / 2
    middle_col = (warehouse.cols - 1) / 2
    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            cell = (row, col)
            if not warehouse.is_valid(cell):
                continue
            central = (
                abs(row - middle_row) <= max(1.0, warehouse.rows * 0.17)
                and abs(col - middle_col) <= max(1.0, warehouse.cols * 0.17)
            )
            risks[cell] = 0.9 if central else 0.05
    return risks


def evaluate_one(planner_name, warehouse, agents, risks, window_size, risk_weight):
    started = time.perf_counter()
    paths = None
    error = ""
    try:
        kwargs = {"window_size": window_size}
        if risk_weight is not None:
            kwargs.update(risk_at=risks.__getitem__, risk_weight=risk_weight)
        paths = pure_whca_star(warehouse, agents, **kwargs)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    runtime_s = time.perf_counter() - started
    valid, validation_error, conflicts = validate_solution(paths, warehouse, agents)
    result = {
        "planner": planner_name,
        "success": valid,
        "runtime_s": runtime_s,
        "conflicts": conflicts if conflicts is not None else "",
        "error": error or validation_error or "",
        "total_physical_moves": "",
        "arrival_sum": "",
        "arrival_makespan": "",
        "high_risk_entries": "",
        "mean_destination_risk": "",
    }
    if not valid or not isinstance(paths, dict):
        return result

    arrival_times = {}
    physical_moves = high_risk_entries = total_transitions = 0
    total_risk = 0.0
    for agent in agents:
        path = paths[agent.agent_id]
        arrival_times[agent.agent_id] = next(
            t for t, pos in enumerate(path) if tuple(pos) == agent.goal
        )
        for current, nxt in pairwise(path):
            if current != nxt:
                physical_moves += 1
            destination_risk = risks[tuple(nxt)]
            if destination_risk >= 0.5:
                high_risk_entries += 1
            total_risk += destination_risk
            total_transitions += 1

    result.update({
        "total_physical_moves": physical_moves,
        "arrival_sum": sum(arrival_times.values()),
        "arrival_makespan": max(arrival_times.values()),
        "high_risk_entries": high_risk_entries,
        "mean_destination_risk": total_risk / total_transitions if total_transitions else 0.0,
    })
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Compare standard and risk-aware Pure WHCA*."
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--output-dir", default="results/risk_aware_whca")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.window_size < 1:
        parser.error("--window-size must be at least 1")

    scenarios = build_congestion_scenarios()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    print("Standard vs risk-aware Pure WHCA*")
    print("Risk maps are synthetic and illustrative, not measured warehouse data.")
    print(f"Scenarios: {len(scenarios)} | repetitions/configuration: {args.runs}")
    print(f"Window size: {args.window_size}\n")

    for scenario_name, (warehouse, agents) in scenarios.items():
        risks = make_synthetic_risk_map(warehouse)
        configurations = [("standard", None)] + [
            (f"risk_weight_{weight:g}", weight) for weight in RISK_WEIGHTS
        ]
        print(f"--- {scenario_name}: {len(agents)} robots ---")
        for planner_name, weight in configurations:
            measurements = [
                evaluate_one(planner_name, warehouse, agents, risks,
                             args.window_size, weight)
                for _ in range(args.runs)
            ]
            successes = [item for item in measurements if item["success"]]
            rows.append({
                "scenario": scenario_name,
                "warehouse_rows": warehouse.rows,
                "warehouse_cols": warehouse.cols,
                "obstacles": len(warehouse.obstacles),
                "robots": len(agents),
                "planner": planner_name,
                "risk_weight": "" if weight is None else weight,
                "window_size": args.window_size,
                "runs": args.runs,
                "successes": len(successes),
                "success_rate_pct": round(100 * len(successes) / args.runs, 2),
                "mean_runtime_ms": round(
                    statistics.mean(item["runtime_s"] for item in measurements) * 1000, 6
                ),
                "mean_physical_moves_successful": (
                    statistics.mean(item["total_physical_moves"] for item in successes)
                    if successes else ""
                ),
                "mean_arrival_sum_successful": (
                    statistics.mean(item["arrival_sum"] for item in successes)
                    if successes else ""
                ),
                "mean_arrival_makespan_successful": (
                    statistics.mean(item["arrival_makespan"] for item in successes)
                    if successes else ""
                ),
                "mean_high_risk_entries_successful": (
                    statistics.mean(item["high_risk_entries"] for item in successes)
                    if successes else ""
                ),
                "mean_destination_risk_successful": (
                    statistics.mean(item["mean_destination_risk"] for item in successes)
                    if successes else ""
                ),
                "invalid_or_failed_runs": args.runs - len(successes),
                "errors": " | ".join(item["error"] for item in measurements if item["error"]),
            })
            last = rows[-1]
            print(
                f"  {planner_name:16s} success={len(successes)}/{args.runs} "
                f"runtime={last['mean_runtime_ms']:.3f} ms "
                f"high-risk-entries={last['mean_high_risk_entries_successful']}"
            )

    csv_path = output_dir / "risk_aware_whca_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to: {csv_path.resolve()}")
    print("Existing benchmark scripts and CSV files were not modified.")


if __name__ == "__main__":
    main()
