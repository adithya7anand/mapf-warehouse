
"""Evaluate risk-aware Pure WHCA* across seeds and risk-map patterns.

Uses randomized connected warehouse layouts and synthetic risk maps.
Existing benchmark scripts and results are not modified.

Run from the project root:
    uv run python examples/benchmark_risk_aware_whca_robustness.py
"""

from __future__ import annotations

import argparse
import csv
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

RISK_PATTERNS = (
    "central_band",
    "bottleneck_cross",
    "storage_aisles",
)


def make_risk_map(warehouse, pattern: str) -> dict:
    """Build a synthetic risk map for one pattern and warehouse."""
    if pattern == "central_band":
        return make_synthetic_risk_map(warehouse)

    risks = {}
    center_row = (warehouse.rows - 1) / 2
    center_col = (warehouse.cols - 1) / 2
    aisle_cols = {
        round(warehouse.cols / 3),
        round(2 * warehouse.cols / 3),
    }

    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            cell = (row, col)
            if not warehouse.is_valid(cell):
                continue

            if pattern == "bottleneck_cross":
                high_risk = (
                    abs(row - center_row) <= max(0.5, warehouse.rows * 0.06)
                    or abs(col - center_col) <= max(0.5, warehouse.cols * 0.06)
                )
            elif pattern == "storage_aisles":
                high_risk = col in aisle_cols
            else:
                raise ValueError(f"Unknown risk pattern: {pattern}")

            risks[cell] = 0.9 if high_risk else 0.05

    return risks


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate outcomes by risk pattern and planner configuration."""
    summaries = []

    for pattern in RISK_PATTERNS:
        for planner_name, weight in CONFIGURATIONS:
            group = [
                row for row in rows
                if row["risk_pattern"] == pattern
                and row["planner"] == planner_name
            ]
            successes = [row for row in group if row["success"]]

            def mean_metric(
                field: str,
                successful_rows=successes,
            ) -> float | str:
                values = [
                    float(row[field])
                    for row in successful_rows
                    if row[field] != ""
                ]
                return round(statistics.mean(values), 4) if values else ""

            summaries.append({
                "risk_pattern": pattern,
                "planner": planner_name,
                "risk_weight": "" if weight is None else weight,
                "scenario_count": len(group),
                "successes": len(successes),
                "success_rate_pct": round(
                    100 * len(successes) / len(group), 2
                ) if group else 0,
                "mean_runtime_ms": round(
                    statistics.mean(float(row["runtime_ms"]) for row in group),
                    4,
                ) if group else "",
                "mean_physical_moves_successful": mean_metric(
                    "total_physical_moves"
                ),
                "mean_arrival_sum_successful": mean_metric("arrival_sum"),
                "mean_arrival_makespan_successful": mean_metric(
                    "arrival_makespan"
                ),
                "mean_high_risk_entries_successful": mean_metric(
                    "high_risk_entries"
                ),
                "mean_destination_risk_successful": mean_metric(
                    "mean_destination_risk"
                ),
            })

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Robustness benchmark for risk-aware Pure WHCA*."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds to evaluate (default: 42 43 44).",
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=30,
        help="Random layouts per seed (default: 30).",
    )
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        default="results/risk_aware_whca_robustness",
    )
    args = parser.parse_args()

    if args.cases < 1:
        parser.error("--cases must be at least 1")
    if args.window_size < 1:
        parser.error("--window-size must be at least 1")
    if not args.seeds:
        parser.error("Provide at least one random seed")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    layout_count = len(args.seeds) * args.cases
    expected_evaluations = (
        layout_count * len(RISK_PATTERNS) * len(CONFIGURATIONS)
    )

    print("Risk-aware Pure WHCA*: robustness benchmark")
    print("All risk maps are synthetic, not measured warehouse data.")
    print(f"Seeds: {args.seeds}")
    print(f"Layouts per seed: {args.cases}")
    print(f"Distinct layouts: {layout_count}")
    print(f"Risk patterns: {', '.join(RISK_PATTERNS)}")
    print(f"Planner evaluations: {expected_evaluations}")
    print(f"Window size: {args.window_size}\n")

    for seed in args.seeds:
        # Generate each layout once; reuse it across every risk pattern
        # and planner configuration.
        import random

        rng = random.Random(seed)

        for case_number in range(1, args.cases + 1):
            _, warehouse, agents = make_random_scenario(rng, case_number)
            scenario_id = f"seed_{seed}_case_{case_number:03d}"

            for pattern in RISK_PATTERNS:
                risks = make_risk_map(warehouse, pattern)
                print(
                    f"--- {scenario_id} | {pattern} | "
                    f"{len(agents)} robots ---"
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
                        "seed": seed,
                        "scenario": scenario_id,
                        "risk_pattern": pattern,
                        "warehouse_rows": warehouse.rows,
                        "warehouse_cols": warehouse.cols,
                        "obstacles": len(warehouse.obstacles),
                        "robots": len(agents),
                        "planner": planner_name,
                        "risk_weight": "" if weight is None else weight,
                        "window_size": args.window_size,
                        "success": result["success"],
                        "runtime_ms": round(
                            result["runtime_s"] * 1000, 6
                        ),
                        "total_physical_moves": result[
                            "total_physical_moves"
                        ],
                        "arrival_sum": result["arrival_sum"],
                        "arrival_makespan": result["arrival_makespan"],
                        "high_risk_entries": result["high_risk_entries"],
                        "mean_destination_risk": result[
                            "mean_destination_risk"
                        ],
                        "conflicts": result["conflicts"],
                        "error": result["error"],
                    })

                    print(
                        f"  {planner_name:16s} "
                        f"success={result['success']} "
                        f"runtime={result['runtime_s'] * 1000:.3f} ms "
                        f"high-risk-entries={result['high_risk_entries']}"
                    )

    summary = summarize(rows)

    per_scenario_path = output_dir / "robustness_per_scenario.csv"
    summary_path = output_dir / "robustness_summary.csv"

    per_scenario_columns = list(rows[0].keys())
    with per_scenario_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=per_scenario_columns)
        writer.writeheader()
        writer.writerows(rows)

    summary_columns = list(summary[0].keys())
    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary)

    print("\n=== Aggregate results by risk pattern ===")
    for item in summary:
        print(
            f"{item['risk_pattern']:18s} "
            f"{item['planner']:16s} "
            f"success={item['successes']}/{item['scenario_count']} "
            f"({item['success_rate_pct']:.1f}%) "
            f"runtime={item['mean_runtime_ms']} ms "
            f"high-risk-entries="
            f"{item['mean_high_risk_entries_successful']}"
        )

    print(f"\nPer-scenario results: {per_scenario_path.resolve()}")
    print(f"Aggregate summary:    {summary_path.resolve()}")
    print("Existing benchmark results were not modified.")


if __name__ == "__main__":
    main()
