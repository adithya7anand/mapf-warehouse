"""Evaluate HMM state estimates across emission-noise and missingness levels."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.hmm import default_hmm_model
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.probabilistic.robustness import with_emission_noise
from mapf_warehouse.simulation.congestion_generator import CongestionGenerator

NOISE_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
MISSING_PROBABILITIES = (0.0, 0.1, 0.3, 0.5)
ROWS = 6
COLS = 8
OBSTACLES = {(1, 3), (2, 3), (4, 5)}
STATES = ("FREE", "CONGESTED", "BLOCKED")
OUTPUT_DIR = Path("results/hmm_estimation_robustness_m1_c2")


def evaluate_seed(
    warehouse: Warehouse,
    valid_cells: list[Position],
    *,
    seed: int,
    steps: int,
    noise_level: float,
    missing_probability: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Score one matched hidden-state timeline and report-dropout stream."""
    model = with_emission_noise(default_hmm_model(), noise_level)
    # Generate complete reports first. Missingness is applied with an
    # independent stream so it cannot change future hidden-state transitions.
    generator = CongestionGenerator(
        model=model,
        seed=seed,
        missing_probability=0.0,
    )
    dropout_rng = random.Random(seed + 1_000_003)
    risk_map = RiskMap(warehouse, model=model)

    correct = 0
    binary_brier_sum = 0.0
    multiclass_brier_sum = 0.0
    log_loss_sum = 0.0
    missing_count = 0
    samples = 0
    calibration_bins = [
        {"count": 0, "predicted": 0.0, "actual": 0}
        for _ in range(10)
    ]

    for _ in range(steps):
        for position in valid_cells:
            report = generator.observe(position)
            actual_state = generator.hidden_state_at(position)
            observation = (
                None
                if dropout_rng.random() < missing_probability
                else report
            )
            missing_count += observation is None

            risk_map.update(position, observation)
            probabilities = risk_map.probabilities_at(position)
            predicted_state = max(probabilities, key=probabilities.get)
            actual_congested = int(actual_state != "FREE")
            predicted_risk = (
                probabilities["CONGESTED"] + probabilities["BLOCKED"]
            )

            correct += predicted_state == actual_state
            binary_brier_sum += (predicted_risk - actual_congested) ** 2
            multiclass_brier_sum += sum(
                (
                    probabilities[state]
                    - int(actual_state == state)
                ) ** 2
                for state in STATES
            )
            log_loss_sum += multiclass_log_loss(
                probabilities,
                actual_state,
            )
            bin_index = min(int(predicted_risk * 10), 9)
            calibration_bins[bin_index]["count"] += 1
            calibration_bins[bin_index]["predicted"] += predicted_risk
            calibration_bins[bin_index]["actual"] += actual_congested
            samples += 1

    metrics: dict[str, object] = {
        "seed": seed,
        "emission_noise": noise_level,
        "missing_probability": missing_probability,
        "steps": steps,
        "sample_count": samples,
        "missing_count": missing_count,
        "accuracy": correct / samples,
        "binary_brier": binary_brier_sum / samples,
        "multiclass_brier": multiclass_brier_sum / samples,
        "multiclass_log_loss": log_loss_sum / samples,
    }
    calibration = [
        {
            "seed": seed,
            "emission_noise": noise_level,
            "missing_probability": missing_probability,
            "risk_bin_lower": index / 10,
            "risk_bin_upper": (index + 1) / 10,
            "sample_count": values["count"],
            "mean_predicted_risk": (
                values["predicted"] / values["count"]
                if values["count"]
                else ""
            ),
            "observed_congestion_rate": (
                values["actual"] / values["count"]
                if values["count"]
                else ""
            ),
        }
        for index, values in enumerate(calibration_bins)
    ]
    return metrics, calibration


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(per_seed: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[float, float], list[dict[str, object]]] = defaultdict(list)
    for row in per_seed:
        groups[(float(row["emission_noise"]), float(row["missing_probability"]))].append(row)

    result = []
    for (noise, missing), rows in sorted(groups.items()):
        summary: dict[str, object] = {
            "emission_noise": noise,
            "missing_probability": missing,
            "seed_count": len(rows),
            "sample_count_per_seed": rows[0]["sample_count"],
            "mean_missing_count": statistics.mean(
                float(row["missing_count"]) for row in rows
            ),
        }
        for metric in (
            "accuracy",
            "binary_brier",
            "multiclass_brier",
            "multiclass_log_loss",
        ):
            values = [float(row[metric]) for row in rows]
            summary[f"mean_{metric}"] = statistics.mean(values)
            summary[f"sd_{metric}"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        result.append(summary)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--noise-levels", type=float, nargs="+", default=NOISE_LEVELS
    )
    parser.add_argument(
        "--missing-probabilities",
        type=float,
        nargs="+",
        default=MISSING_PROBABILITIES,
    )
    args = parser.parse_args()
    if args.seeds < 1 or args.steps < 1:
        parser.error("--seeds and --steps must be at least 1")
    if any(not 0.0 <= value <= 1.0 for value in args.noise_levels):
        parser.error("all --noise-levels must be between 0 and 1")
    if any(
        not 0.0 <= value <= 1.0
        for value in args.missing_probabilities
    ):
        parser.error("all --missing-probabilities must be between 0 and 1")

    warehouse = Warehouse(ROWS, COLS, OBSTACLES)
    valid_cells = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLS)
        if warehouse.is_valid((row, col))
    ]
    per_seed = []
    calibration_rows = []
    for noise in args.noise_levels:
        for missing in args.missing_probabilities:
            for seed in range(args.first_seed, args.first_seed + args.seeds):
                metrics, calibration = evaluate_seed(
                    warehouse,
                    valid_cells,
                    seed=seed,
                    steps=args.steps,
                    noise_level=noise,
                    missing_probability=missing,
                )
                per_seed.append(metrics)
                calibration_rows.extend(calibration)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_seed_metrics.csv", per_seed)
    write_csv(args.output_dir / "summary.csv", summarize(per_seed))
    write_csv(args.output_dir / "calibration.csv", calibration_rows)
    (args.output_dir / "experiment_notes.txt").write_text(
        "Emission noise blends each true state emission row toward a uniform "
        "report distribution: B_noise=(1-noise)*B+(noise)*Uniform. The "
        "estimator is matched to the generating A, B_noise and pi for each "
        "condition. Missing reports are dropped from complete reports using "
        "an independent seeded random stream, so all conditions with the "
        "same seed share the same hidden-state trajectory and nested dropout "
        "draws. Scores use every valid cell-step; calibration is binned by "
        "predicted non-FREE risk. Summary means and standard deviations are "
        "computed across seeds.\n",
        encoding="utf-8",
    )
    print(f"Seeds: {args.seeds}; steps: {args.steps}")
    print(f"Noise levels: {args.noise_levels}")
    print(f"Missing probabilities: {args.missing_probabilities}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
