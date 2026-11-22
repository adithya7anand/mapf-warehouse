import argparse
import csv
from collections import defaultdict
from pathlib import Path

from mapf_warehouse.models.warehouse import Warehouse
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.simulation.environment import SimulationEnvironment


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate HMM risk predictions against synthetic ground truth."
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument("--output-dir", default="results/drop3d")
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not 0.0 <= args.missing_probability <= 1.0:
        parser.error("--missing-probability must be between 0 and 1")

    warehouse = Warehouse(
        rows=6,
        cols=8,
        obstacles={(1, 3), (2, 3), (4, 5)},
    )
    environment = SimulationEnvironment(
        warehouse,
        seed=args.seed,
        missing_probability=args.missing_probability,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "risk_evaluation.csv"
    summary_path = output_dir / "risk_evaluation_summary.txt"

    rows = []
    for _ in range(args.steps):
        environment.step()

        for position, actual_state in environment.last_hidden_states.items():
            probabilities = environment.risk_map.probabilities_at(position)
            predicted_risk = (
                probabilities["CONGESTED"] + probabilities["BLOCKED"]
            )
            actual_congested = int(actual_state != "FREE")
            binary_brier = (predicted_risk - actual_congested) ** 2

            multiclass_brier = sum(
                (
                    probabilities[state]
                    - int(actual_state == state)
                ) ** 2
                for state in ("FREE", "CONGESTED", "BLOCKED")
            )
            log_loss = multiclass_log_loss(probabilities, actual_state)
            predicted_state = max(probabilities, key=probabilities.get)
            observation = environment.last_observations[position]

            rows.append({
                "step": environment.step_number,
                "row": position[0],
                "col": position[1],
                "ground_truth_state": actual_state,
                "observation": observation or "MISSING",
                "p_free": probabilities["FREE"],
                "p_congested": probabilities["CONGESTED"],
                "p_blocked": probabilities["BLOCKED"],
                "predicted_risk": predicted_risk,
                "actual_congested": actual_congested,
                "binary_brier": binary_brier,
                "multiclass_brier": multiclass_brier,
                "multiclass_log_loss": log_loss,
                "state_correct": int(predicted_state == actual_state),
            })

    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    count = len(rows)
    mean_binary_brier = sum(r["binary_brier"] for r in rows) / count
    mean_multiclass_brier = sum(r["multiclass_brier"] for r in rows) / count
    mean_log_loss = sum(r["multiclass_log_loss"] for r in rows) / count
    state_accuracy = sum(r["state_correct"] for r in rows) / count
    missing_rows = [r for r in rows if r["observation"] == "MISSING"]
    observed_rows = [r for r in rows if r["observation"] != "MISSING"]

    def mean_brier(records):
        return (
            sum(r["binary_brier"] for r in records) / len(records)
            if records else None
        )

    bins = defaultdict(list)
    for record in rows:
        bin_index = min(int(record["predicted_risk"] * 10), 9)
        bins[bin_index].append(record)

    summary = [
        "DROP 3D - SYNTHETIC RISK EVALUATION",
        f"Seed: {args.seed}",
        f"Steps: {args.steps}",
        f"Missing-observation probability: {args.missing_probability:.3f}",
        f"Cell-step samples: {count}",
        f"Missing observations: {len(missing_rows)}",
        f"Observed readings: {len(observed_rows)}",
        f"Binary Brier score: {mean_binary_brier:.6f}",
        f"Multiclass Brier score: {mean_multiclass_brier:.6f}",
        f"Multiclass log-loss: {mean_log_loss:.6f}",
        f"Most-probable-state accuracy: {state_accuracy:.4f}",
        f"Binary Brier, missing readings: {mean_brier(missing_rows)}",
        f"Binary Brier, observed readings: {mean_brier(observed_rows)}",
        "",
        "CALIBRATION BY PREDICTED-RISK BIN",
        "bin, samples, mean_predicted_risk, actual_congestion_rate",
    ]

    for bin_index in range(10):
        records = bins[bin_index]
        if not records:
            continue
        predicted = sum(r["predicted_risk"] for r in records) / len(records)
        actual = sum(r["actual_congested"] for r in records) / len(records)
        summary.append(
            f"{bin_index / 10:.1f}-{(bin_index + 1) / 10:.1f}, "
            f"{len(records)}, {predicted:.4f}, {actual:.4f}"
        )

    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nDetailed CSV: {csv_path}")
    print(f"Summary report: {summary_path}")


if __name__ == "__main__":
    main()
