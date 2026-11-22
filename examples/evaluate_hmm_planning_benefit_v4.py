
from __future__ import annotations

import csv
import time
from pathlib import Path
from statistics import mean, stdev

# Reuse the experiment helpers from V3.
from evaluate_hmm_planning_benefit_v3 import (
    COLS,
    GOAL,
    HIGH_RISK_CELLS,
    MISSING_PROBABILITY,
    OBSERVATION_STEPS,
    OBSTACLES,
    ROWS,
    SEEDS,
    START,
    build_risk_map,
    evaluate_path,
    generate_timeline,
    path_risk,
)

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse

OUTPUT_DIR = Path("results/hmm_planning_benefit_v4")
RISK_WEIGHTS = [0.0, 1.0, 2.0, 5.0, 10.0]


def sample_sd(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    warehouse = Warehouse(
        rows=ROWS,
        cols=COLS,
        obstacles=set(OBSTACLES),
    )
    valid_cells = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLS)
        if warehouse.is_valid((row, col))
    ]

    if not warehouse.is_valid(START) or not warehouse.is_valid(GOAL):
        raise ValueError("Start or goal is not a valid warehouse cell.")

    fixed_risks = {
        position: 0.9 if position in HIGH_RISK_CELLS else 0.05
        for position in valid_cells
    }

    timeline_length = OBSERVATION_STEPS + ROWS * COLS
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []

    for seed in SEEDS:
        observations, hidden_states = generate_timeline(
            warehouse,
            valid_cells,
            seed,
            timeline_length,
        )
        hmm_map = build_risk_map(
            warehouse,
            valid_cells,
            observations,
        )

        # Standard A* is weight-independent, so calculate it once per seed.
        started = time.perf_counter()
        standard_path = astar(warehouse, START, GOAL)
        standard_time_ms = (time.perf_counter() - started) * 1000

        if standard_path is None:
            raise RuntimeError(f"Standard A* failed for seed {seed}.")

        standard_congested, standard_rate = evaluate_path(
            standard_path,
            hidden_states,
        )
        standard_moves = len(standard_path) - 1

        rows.append({
            "seed": seed,
            "risk_weight": "",
            "planner": "standard_astar",
            "found": True,
            "moves": standard_moves,
            "predicted_cumulative_risk": "0.000000",
            "actual_congested_destinations": standard_congested,
            "actual_congestion_rate": f"{standard_rate:.6f}",
            "risk_aware_objective": f"{standard_moves:.6f}",
            "planning_time_ms": f"{standard_time_ms:.6f}",
        })

        for weight in RISK_WEIGHTS:
            planners = {
                "fixed_risk_astar": (
                    lambda risks=fixed_risks, w=weight: risk_aware_astar(
                        warehouse,
                        START,
                        GOAL,
                        risk_at=risks.__getitem__,
                        risk_weight=w,
                    )
                ),
                "hmm_risk_astar": (
                    lambda risk_map=hmm_map, w=weight: risk_aware_astar(
                        warehouse,
                        START,
                        GOAL,
                        risk_at=risk_map.risk,
                        risk_weight=w,
                    )
                ),
            }

            risk_functions = {
                "fixed_risk_astar": fixed_risks.__getitem__,
                "hmm_risk_astar": hmm_map.risk,
            }

            for planner_name, planner in planners.items():
                started = time.perf_counter()
                path = planner()
                planning_time_ms = (time.perf_counter() - started) * 1000

                if path is None:
                    rows.append({
                        "seed": seed,
                        "risk_weight": weight,
                        "planner": planner_name,
                        "found": False,
                        "moves": "",
                        "predicted_cumulative_risk": "",
                        "actual_congested_destinations": "",
                        "actual_congestion_rate": "",
                        "risk_aware_objective": "",
                        "planning_time_ms": f"{planning_time_ms:.6f}",
                    })
                    continue

                moves = len(path) - 1
                predicted_risk = path_risk(
                    path,
                    risk_functions[planner_name],
                )
                congested, congestion_rate = evaluate_path(
                    path,
                    hidden_states,
                )

                rows.append({
                    "seed": seed,
                    "risk_weight": weight,
                    "planner": planner_name,
                    "found": True,
                    "moves": moves,
                    "predicted_cumulative_risk": f"{predicted_risk:.6f}",
                    "actual_congested_destinations": congested,
                    "actual_congestion_rate": f"{congestion_rate:.6f}",
                    "risk_aware_objective": (
                        f"{moves + weight * predicted_risk:.6f}"
                    ),
                    "planning_time_ms": f"{planning_time_ms:.6f}",
                })

                if planner_name == "hmm_risk_astar":
                    paired_rows.append({
                        "seed": seed,
                        "risk_weight": weight,
                        "standard_moves": standard_moves,
                        "hmm_moves": moves,
                        "standard_congested": standard_congested,
                        "hmm_congested": congested,
                        "congested_difference_hmm_minus_standard": (
                            congested - standard_congested
                        ),
                        "standard_rate": f"{standard_rate:.6f}",
                        "hmm_rate": f"{congestion_rate:.6f}",
                        "rate_difference_hmm_minus_standard": (
                            f"{congestion_rate - standard_rate:.6f}"
                        ),
                    })

    results_path = OUTPUT_DIR / "planning_benefit_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    paired_path = OUTPUT_DIR / "paired_seed_comparison.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(paired_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    summary = [
        "HMM PLANNING BENEFIT V4 — RISK-WEIGHT SENSITIVITY",
        f"Seeds: {list(SEEDS)}",
        f"Risk weights: {RISK_WEIGHTS}",
        f"Warm-up steps: {OBSERVATION_STEPS}",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Start: {START}; Goal: {GOAL}",
        "Each seed uses one pre-generated timeline shared across planners.",
        "HMM beliefs use warm-up observations only.",
        "Hidden states score destinations at arrival time.",
        "",
        (
            "planner,weight,success_rate,mean_moves,sd_moves,"
            "mean_congested_destinations,mean_congestion_rate,"
            "mean_predicted_risk,mean_planning_time_ms"
        ),
    ]

    for weight in RISK_WEIGHTS:
        for planner_name in ("standard_astar", "fixed_risk_astar", "hmm_risk_astar"):
            subset = [
                row for row in rows
                if row["planner"] == planner_name
                and row["found"]
                and (
                    row["risk_weight"] == ""
                    if planner_name == "standard_astar"
                    else float(row["risk_weight"]) == weight
                )
            ]
            if not subset:
                continue

            summary.append(
                f"{planner_name},{weight},"
                f"{len(subset) / len(SEEDS):.3f},"
                f"{mean([float(r['moves']) for r in subset]):.3f},"
                f"{sample_sd([float(r['moves']) for r in subset]):.3f},"
                f"{mean([float(r['actual_congested_destinations']) for r in subset]):.3f},"
                f"{mean([float(r['actual_congestion_rate']) for r in subset]):.6f},"
                f"{mean([float(r['predicted_cumulative_risk']) for r in subset]):.6f},"
                f"{mean([float(r['planning_time_ms']) for r in subset]):.6f}"
            )

    summary.extend([
        "",
        "PAIRED HMM MINUS STANDARD A* BY RISK WEIGHT",
    ])

    for weight in RISK_WEIGHTS:
        subset = [
            row for row in paired_rows
            if float(row["risk_weight"]) == weight
        ]
        differences = [
            float(row["rate_difference_hmm_minus_standard"])
            for row in subset
        ]
        count_differences = [
            float(row["congested_difference_hmm_minus_standard"])
            for row in subset
        ]
        summary.append(
            f"weight={weight}, paired_seeds={len(subset)},"
            f" mean_rate_difference={mean(differences):.6f},"
            f" sd_rate_difference={sample_sd(differences):.6f},"
            f" mean_congested_count_difference={mean(count_differences):.3f}"
        )

    summary.extend([
        "",
        "LIMITATIONS",
        "Synthetic model only; not real warehouse validation.",
        "The fixed-risk map is illustrative and independent of generated states.",
        "Each planner uses one static risk snapshot and does not replan.",
        "Arrival-time scoring uses the same timeline but different paths.",
        "Robot-robot conflicts and travel delays are not modelled.",
        "Planning-time measurements may be noisy.",
    ])

    summary_path = OUTPUT_DIR / "planning_benefit_summary.txt"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\n".join(summary))
    print(f"\nDetailed results: {results_path}")
    print(f"Paired comparisons: {paired_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
