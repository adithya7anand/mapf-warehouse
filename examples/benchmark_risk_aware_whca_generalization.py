
"""Test risk-aware Pure WHCA* across randomized warehouse layouts.

Uses the existing randomized scenario generator and synthetic risk maps.
Writes results to a new directory without modifying existing benchmark CSVs.

Run from the project root:
    uv run python examples/benchmark_risk_aware_whca_generalization.py
    uv run python examples/benchmark_risk_aware_whca_generalization.py --cases 30 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path

from benchmark_risk_aware_whca import (
    evaluate_one,
    make_synthetic_risk_map,
)
from benchmark_whca_randomized import make_random_scenario

CONFIGURATIONS = (
    ("standard", None),
    ("risk_weight_1", 1.0),
    ("risk_weight_2", 2.0),
    ("risk_weight_5", 5.0),
)

RESULT_COLUMNS = [
    "scenario",
    "warehouse_rows",
    "warehouse_cols",
    "obstacles",
    "robots",
    "planner",
    "risk_weight",
    "window_size",
    "success",
    "runtime_ms",
    "total_physical_moves",
    "arrival_sum",
    "arrival_makespan",
    "high_risk_entries",
    "mean_destination_risk",
    "conflicts",
    "error",
]


def build_summary(rows: list[dict]) -> list[dict]:
    """Aggregate outcomes across distinct scenarios for each configuration."""
    summaries = []

    for planner_name, weight in CONFIGURATIONS:
        group = [row for row in rows if row["planner"] == planner_name]
        successes = [row for row in group if row["success"]]
        successful_count = len(successes)

        def mean_success_metric(field: str, successful_rows=successes):
            values = [
                float(row[field])
                for row in successful_rows
                if row[field] != ""
            ]
            return round(statistics.mean(values), 4) if values else ""

        summaries.append({
            "planner": planner_name,
            "risk_weight": "" if weight is None else weight,
            "scenarios": len(group),
            "successes": successful_count,
            "success_rate_pct": round(
                100 * successful_count / len(group), 2
            ) if group else 0,
            "mean_runtime_ms": round(
                statistics.mean(float(row["runtime_ms"]) for row in group), 4
            ) if group else "",
            "mean_physical_moves_successful": mean_success_metric(
                "total_physical_moves"
            ),
            "mean_arrival_sum_successful": mean_success_metric("arrival_sum"),
            "mean_arrival_makespan_successful": mean_success_metric(
                "arrival_makespan"
            ),
            "mean_high_risk_entries_successful": mean_success_metric(
                "high_risk_entries"
            ),
            "mean_destination_risk_successful": mean_success_metric(
                "mean_destination_risk"
            ),
        })

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generalization benchmark for risk-aware Pure WHCA*."
    )
    parser.add_argument("--cases", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        default="results/risk_aware_whca_generalization",
    )
    args = parser.parse_args()

    if args.cases < 1:
        parser.error("--cases must be at least 1")
    if args.window_size < 1:
        parser.error("--window-size must be at least 1")

    rng = random.Random(args.seed)

    # Generate each scenario once, then evaluate every planner on that same layout.
    scenarios = [
        make_random_scenario(rng, case_number)
        for case_number in range(1, args.cases + 1)
    ]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    print("Risk-aware Pure WHCA*: randomized generalization benchmark")
    print("Risk maps are synthetic, not measured warehouse data.")
    print(
        f"Scenarios: {len(scenarios)} | configurations: {len(CONFIGURATIONS)} "
        f"| seed: {args.seed}"
    )
    print(f"Window size: {args.window_size}\n")

    for scenario_name, warehouse, agents in scenarios:
        risks = make_synthetic_risk_map(warehouse)

        print(
            f"--- {scenario_name}: {warehouse.rows}x{warehouse.cols}, "
            f"{len(warehouse.obstacles)} obstacles, {len(agents)} robots ---"
        )

        for planner_name, weight in CONFIGURATIONS:
            result = evaluate_one(
                planner_name,
                warehouse,
                agents,
                risks,
                args.window_size,
                weight,
            )

            rows.append({
                "scenario": scenario_name,
                "warehouse_rows": warehouse.rows,
                "warehouse_cols": warehouse.cols,
                "obstacles": len(warehouse.obstacles),
                "robots": len(agents),
                "planner": planner_name,
                "risk_weight": "" if weight is None else weight,
                "window_size": args.window_size,
                "success": result["success"],
                "runtime_ms": round(result["runtime_s"] * 1000, 6),
                "total_physical_moves": result["total_physical_moves"],
                "arrival_sum": result["arrival_sum"],
                "arrival_makespan": result["arrival_makespan"],
                "high_risk_entries": result["high_risk_entries"],
                "mean_destination_risk": result["mean_destination_risk"],
                "conflicts": result["conflicts"],
                "error": result["error"],
            })

            print(
                f"  {planner_name:16s} "
                f"success={result['success']} "
                f"runtime={result['runtime_s'] * 1000:.3f} ms "
                f"high-risk-entries={result['high_risk_entries']}"
            )

    summary = build_summary(rows)

    per_scenario_path = output_dir / "generalization_per_scenario.csv"
    summary_path = output_dir / "generalization_summary.csv"

    with per_scenario_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\n=== Aggregate results across randomized scenarios ===")
    for item in summary:
        print(
            f"{item['planner']:16s} "
            f"success={item['successes']}/{item['scenarios']} "
            f"({item['success_rate_pct']:.1f}%) "
            f"runtime={item['mean_runtime_ms']} ms "
            f"high-risk-entries={item['mean_high_risk_entries_successful']}"
        )

    print(f"\nPer-scenario results: {per_scenario_path.resolve()}")
    print(f"Aggregate summary:    {summary_path.resolve()}")
    print("Existing benchmark scripts and CSV files were not modified.")


if __name__ == "__main__":
    main()
