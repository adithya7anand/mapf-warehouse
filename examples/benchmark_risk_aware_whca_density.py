
"""Evaluate risk-aware WHCA* across controlled risk-map densities.

Uses randomized warehouse layouts and synthetic risk maps.
Existing benchmark scripts and results are not modified.

Run from the project root:
    uv run python examples/benchmark_risk_aware_whca_density.py
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path

from benchmark_risk_aware_whca import evaluate_one
from benchmark_whca_randomized import make_random_scenario

RISK_DENSITIES = (0.10, 0.25, 0.40)
LOW_RISK_VALUE = 0.05
HIGH_RISK_VALUE = 0.90

RISK_PATTERNS = (
    "central_band",
    "bottleneck_cross",
    "storage_aisles",
)

CONFIGURATIONS = (
    ("standard", None),
    ("risk_weight_1", 1.0),
    ("risk_weight_2", 2.0),
    ("risk_weight_5", 5.0),
)


def make_density_risk_map(
    warehouse,
    pattern: str,
    density: float,
) -> dict:
    """Create a spatially structured risk map at a controlled density.

    The highest-scoring valid cells are marked high risk. The number
    selected is rounded to the nearest integer, so actual density may
    differ slightly from the requested density on small warehouses.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be between 0 and 1")

    valid_cells = [
        (row, col)
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    ]

    if not valid_cells:
        raise ValueError("Warehouse has no valid cells")

    center_row = (warehouse.rows - 1) / 2
    center_col = (warehouse.cols - 1) / 2

    aisle_cols = {
        round(warehouse.cols / 3),
        round(2 * warehouse.cols / 3),
    }

    scored_cells = []

    for row, col in valid_cells:
        if pattern == "central_band":
            score = -(
                abs(row - center_row) / max(1, warehouse.rows)
                + abs(col - center_col) / max(1, warehouse.cols)
            )
        elif pattern == "bottleneck_cross":
            score = -min(
                abs(row - center_row) / max(1, warehouse.rows),
                abs(col - center_col) / max(1, warehouse.cols),
            )
        elif pattern == "storage_aisles":
            score = (
                1.0 if col in aisle_cols else 0.0
            )
            # Prefer cells nearer the warehouse centre within aisle
            # columns; this gives deterministic tie-breaking.
            score -= abs(row - center_row) / (
                1000 * max(1, warehouse.rows)
            )
        else:
            raise ValueError(f"Unknown risk pattern: {pattern}")

        scored_cells.append((score, row, col))

    # Stable deterministic ordering: spatial score, then coordinates.
    scored_cells.sort(key=lambda item: (-item[0], item[1], item[2]))

    high_risk_count = int(len(valid_cells) * density + 0.5)
    high_risk_cells = {
        (row, col)
        for _, row, col in scored_cells[:high_risk_count]
    }

    risks = {
        cell: (
            HIGH_RISK_VALUE
            if cell in high_risk_cells
            else LOW_RISK_VALUE
        )
        for cell in valid_cells
    }

    return risks


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate outcomes by requested density, pattern, and planner."""
    summaries = []

    for density in RISK_DENSITIES:
        for pattern in RISK_PATTERNS:
            for planner_name, weight in CONFIGURATIONS:
                group = [
                    row for row in rows
                    if row["requested_risk_density"] == density
                    and row["risk_pattern"] == pattern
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
                    return (
                        round(statistics.mean(values), 4)
                        if values else ""
                    )

                summaries.append({
                    "requested_risk_density": density,
                    "risk_pattern": pattern,
                    "planner": planner_name,
                    "risk_weight": "" if weight is None else weight,
                    "scenario_count": len(group),
                    "successes": len(successes),
                    "success_rate_pct": round(
                        100 * len(successes) / len(group), 2
                    ) if group else 0.0,
                    "mean_actual_risk_density_pct": round(
                        statistics.mean(
                            float(row["actual_risk_density_pct"])
                            for row in group
                        ), 3
                    ) if group else "",
                    "mean_runtime_ms": round(
                        statistics.mean(
                            float(row["runtime_ms"]) for row in group
                        ), 4
                    ) if group else "",
                    "mean_physical_moves_successful": mean_metric(
                        "total_physical_moves"
                    ),
                    "mean_arrival_sum_successful": mean_metric(
                        "arrival_sum"
                    ),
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
        description="Risk-density sensitivity benchmark for Pure WHCA*."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
    )
    parser.add_argument("--cases", type=int, default=30)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        default="results/risk_aware_whca_density",
    )
    args = parser.parse_args()

    if not args.seeds:
        parser.error("Provide at least one random seed.")
    if args.cases < 1:
        parser.error("--cases must be at least 1.")
    if args.window_size < 1:
        parser.error("--window-size must be at least 1.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    layout_count = len(args.seeds) * args.cases
    expected = (
        layout_count
        * len(RISK_PATTERNS)
        * len(RISK_DENSITIES)
        * len(CONFIGURATIONS)
    )

    print("Risk-aware Pure WHCA*: risk-density benchmark")
    print("Risk maps are synthetic, not measured warehouse data.")
    print(f"Seeds: {args.seeds}")
    print(f"Layouts per seed: {args.cases}")
    print(f"Distinct layouts: {layout_count}")
    print(f"Requested risk densities: {RISK_DENSITIES}")
    print(f"Risk patterns: {', '.join(RISK_PATTERNS)}")
    print(f"Planner evaluations: {expected}")
    print(f"Window size: {args.window_size}\n")

    for seed in args.seeds:
        rng = random.Random(seed)

        for case_number in range(1, args.cases + 1):
            _, warehouse, agents = make_random_scenario(
                rng, case_number
            )
            scenario_id = f"seed_{seed}_case_{case_number:03d}"

            for pattern in RISK_PATTERNS:
                for density in RISK_DENSITIES:
                    risks = make_density_risk_map(
                        warehouse, pattern, density
                    )

                    actual_density = (
                        sum(
                            risk >= 0.5
                            for risk in risks.values()
                        )
                        / len(risks)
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
                            "requested_risk_density": density,
                            "actual_risk_density_pct": round(
                                actual_density * 100, 4
                            ),
                            "high_risk_cell_count": sum(
                                risk >= 0.5 for risk in risks.values()
                            ),
                            "valid_cell_count": len(risks),
                            "warehouse_rows": warehouse.rows,
                            "warehouse_cols": warehouse.cols,
                            "obstacles": len(warehouse.obstacles),
                            "robots": len(agents),
                            "planner": planner_name,
                            "risk_weight": (
                                "" if weight is None else weight
                            ),
                            "window_size": args.window_size,
                            "success": result["success"],
                            "runtime_ms": round(
                                result["runtime_s"] * 1000, 6
                            ),
                            "conflicts": result["conflicts"],
                            "error": result["error"],
                            "total_physical_moves": result[
                                "total_physical_moves"
                            ],
                            "arrival_sum": result["arrival_sum"],
                            "arrival_makespan": result[
                                "arrival_makespan"
                            ],
                            "high_risk_entries": result[
                                "high_risk_entries"
                            ],
                            "mean_destination_risk": result[
                                "mean_destination_risk"
                            ],
                        })

    summary = summarize(rows)

    per_scenario_path = output_dir / "density_per_scenario.csv"
    summary_path = output_dir / "density_summary.csv"

    with per_scenario_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with summary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nDensity sensitivity summary")
    for item in summary:
        print(
            f"density={item['requested_risk_density']:.0%} "
            f"{item['risk_pattern']:18s} "
            f"{item['planner']:16s} "
            f"success={item['successes']}/{item['scenario_count']} "
            f"({item['success_rate_pct']:.1f}%) "
            f"runtime={item['mean_runtime_ms']} ms "
            f"high-risk-entries="
            f"{item['mean_high_risk_entries_successful']}"
        )

    print(f"\nEvaluations recorded: {len(rows)}")
    print(f"Per-scenario results: {per_scenario_path.resolve()}")
    print(f"Aggregate summary:    {summary_path.resolve()}")
    print("Existing benchmark scripts and results were not modified.")


if __name__ == "__main__":
    main()
