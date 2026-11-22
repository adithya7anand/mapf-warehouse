import argparse
import csv
from pathlib import Path

from mapf_warehouse.models.warehouse import Warehouse
from mapf_warehouse.probabilistic.baselines import (
    HMMRiskPredictor,
    LastObservationRiskPredictor,
    observation_only_risk,
    static_risk,
    stationary_risk,
)
from mapf_warehouse.probabilistic.hmm import default_hmm_model
from mapf_warehouse.simulation.congestion_generator import CongestionGenerator


def brier_score(prediction, actual):
    return (prediction - actual) ** 2


def main():
    parser = argparse.ArgumentParser(
        description="Compare static, observation-only and HMM risk predictors."
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=42)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument("--output-dir", default="results/drop3d_baselines")
    args = parser.parse_args()

    if args.steps < 1 or args.seeds < 1:
        parser.error("--steps and --seeds must be at least 1")
    if not 0.0 <= args.missing_probability <= 1.0:
        parser.error("--missing-probability must be between 0 and 1")

    model = default_hmm_model()
    warehouse = Warehouse(
        rows=6,
        cols=8,
        obstacles={(1, 3), (2, 3), (4, 5)},
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "baseline_comparison.csv"
    summary_path = output_dir / "baseline_comparison_summary.txt"

    records = []
    stationary_baseline_risk = stationary_risk(model)

    for seed in range(args.first_seed, args.first_seed + args.seeds):
        generator = CongestionGenerator(
            model=model,
            seed=seed,
            missing_probability=args.missing_probability,
        )
        hmm_predictors = {}
        last_observation_predictors = {}
        for row in range(warehouse.rows):
            for col in range(warehouse.cols):
                position = (row, col)
                if warehouse.is_valid(position):
                    hmm_predictors[position] = HMMRiskPredictor(model)
                    last_observation_predictors[position] = (
                        LastObservationRiskPredictor(model)
                    )

        for step in range(1, args.steps + 1):
            for row in range(warehouse.rows):
                for col in range(warehouse.cols):
                    position = (row, col)
                    if not warehouse.is_valid(position):
                        continue

                    observation = generator.observe(position)
                    actual_state = generator.hidden_state_at(position)
                    actual_congested = int(actual_state != "FREE")

                    predictions = {
                        "last_observation": (
                            last_observation_predictors[position].update(
                                observation
                            )
                        ),
                        "stationary_distribution": stationary_baseline_risk,
                        "known_parameter_hmm": hmm_predictors[
                            position
                        ].update(observation),
                        "static_initial_prior": static_risk(model),
                        "observation_only_current_report": observation_only_risk(
                            observation, model
                        ),
                    }

                    for predictor, risk in predictions.items():
                        records.append({
                            "seed": seed,
                            "step": step,
                            "row": row,
                            "col": col,
                            "observation": observation or "MISSING",
                            "ground_truth_state": actual_state,
                            "actual_congested": actual_congested,
                            "predictor": predictor,
                            "predicted_risk": risk,
                            "binary_brier": brier_score(
                                risk, actual_congested
                            ),
                        })

    fields = list(records[0])
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    predictor_names = (
        "last_observation",
        "stationary_distribution",
        "known_parameter_hmm",
        "static_initial_prior",
        "observation_only_current_report",
    )
    summary = [
        "DROP 3D - BASELINE COMPARISON",
        f"Seeds: {args.first_seed} to {args.first_seed + args.seeds - 1}",
        f"Steps per seed: {args.steps}",
        f"Missing-observation probability: {args.missing_probability:.3f}",
        f"Cell-step samples per predictor: {args.seeds * args.steps * sum(1 for r in range(warehouse.rows) for c in range(warehouse.cols) if warehouse.is_valid((r, c)))}",
        f"{args.seeds * args.steps * sum(1 for r in range(warehouse.rows) for c in range(warehouse.cols) if warehouse.is_valid((r, c)))}",
        "",
        "AGGREGATE BINARY BRIER SCORES (lower is better)",
        "predictor,all_samples,observed_samples,missing_samples",
    ]

    for predictor in predictor_names:
        selected = [r for r in records if r["predictor"] == predictor]
        observed = [r for r in selected if r["observation"] != "MISSING"]
        missing = [r for r in selected if r["observation"] == "MISSING"]

        def mean_score(items):
            return (
                sum(r["binary_brier"] for r in items) / len(items)
                if items else float("nan")
            )

        summary.append(
            f"{predictor},"
            f"{mean_score(selected):.6f},"
            f"{mean_score(observed):.6f},"
            f"{mean_score(missing):.6f}"
        )

    summary.append("")
    summary.append("PER-SEED BINARY BRIER SCORES")
    summary.append("seed,predictor,brier_score")

    for seed in range(args.first_seed, args.first_seed + args.seeds):
        for predictor in predictor_names:
            selected = [
                r for r in records
                if r["seed"] == seed and r["predictor"] == predictor
            ]
            summary.append(
                f"{seed},{predictor},"
                f"{sum(r['binary_brier'] for r in selected) / len(selected):.6f}"
            )

    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nDetailed CSV: {detail_path}")
    print(f"Summary report: {summary_path}")


if __name__ == "__main__":
    main()
