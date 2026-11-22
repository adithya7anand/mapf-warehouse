"""Train a shared HMM from segment logs and evaluate it on held-out seeds."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic import (
    HMMModel,
    fit_baum_welch,
)
from mapf_warehouse.probabilistic.hmm import canonicalize_states, default_hmm_model
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.simulation.congestion_generator import CongestionGenerator

ROWS = 5
COLS = 8
OUTPUT_DIR = Path("results/hmm_segment_learning_m1_c3")
MISSING_PROBABILITY = 0.1
CALIBRATION_BINS = 10


def segment_layout() -> tuple[Warehouse, dict[Position, str], dict[str, Position]]:
    """Make a small warehouse whose columns are shared aisle segments."""
    warehouse = Warehouse(ROWS, COLS, set())
    cell_to_segment = {
        (row, col): f"aisle_{col}"
        for row in range(ROWS)
        for col in range(COLS)
    }
    representatives = {
        f"aisle_{col}": (0, col)
        for col in range(COLS)
    }
    return warehouse, cell_to_segment, representatives


def collect_training_sequences(
    model: HMMModel,
    representatives: dict[str, Position],
    *,
    seeds: list[int],
    steps: int,
    missing_probability: float,
) -> list[tuple[str | None, ...]]:
    """Collect observation-only sequences, one per seed and segment."""
    sequences = []
    for seed in seeds:
        generator = CongestionGenerator(
            model=model,
            seed=seed,
            missing_probability=missing_probability,
        )
        segment_logs = {segment: [] for segment in representatives}
        for _ in range(steps):
            for segment, position in representatives.items():
                segment_logs[segment].append(generator.observe(position))
        sequences.extend(tuple(log) for log in segment_logs.values())
    return sequences


def random_initial_model(seed: int) -> HMMModel:
    """Create independent stochastic A, B, and pi values for one restart."""
    rng = random.Random(seed)

    def row(length: int) -> tuple[float, ...]:
        values = [rng.uniform(0.1, 1.0) for _ in range(length)]
        total = sum(values)
        return tuple(value / total for value in values)

    states = default_hmm_model().hidden_states
    observations = default_hmm_model().observations
    return HMMModel(
        hidden_states=states,
        observations=observations,
        initial=row(len(states)),
        transition=tuple(row(len(states)) for _ in states),
        emission=tuple(row(len(observations)) for _ in states),
    )


def fit_restarts(
    sequences: list[tuple[str | None, ...]],
    *,
    restart_seeds: list[int],
    max_iterations: int,
    tolerance: float,
) -> tuple[HMMModel, list[dict[str, object]]]:
    """Fit independent restarts and return the best converged model."""
    diagnostics = []
    candidates = []

    for restart, seed in enumerate(restart_seeds, start=1):
        started = time.perf_counter()
        result = fit_baum_welch(
            sequences,
            initial_model=random_initial_model(seed),
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        elapsed = time.perf_counter() - started
        likelihood = result.log_likelihood_history[-1]
        diagnostics.append({
            "restart": restart,
            "seed": seed,
            "converged": result.converged,
            "iterations": result.iterations,
            "training_log_likelihood": likelihood,
            "runtime_seconds": elapsed,
            "selected": False,
        })
        if result.converged:
            candidates.append((restart, likelihood, result.model))

    if not candidates:
        raise RuntimeError(
            "No Baum-Welch restart converged; increase training data or "
            "max_iterations before evaluating a model."
        )

    best_restart, _, best_model = max(candidates, key=lambda item: item[1])
    diagnostics[best_restart - 1]["selected"] = True
    return canonicalize_states(best_model), diagnostics


def evaluate_heldout(
    learned_model: HMMModel,
    warehouse: Warehouse,
    cell_to_segment: dict[Position, str],
    representatives: dict[str, Position],
    *,
    seeds: list[int],
    steps: int,
    missing_probability: float,
    generator_model: HMMModel,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Score posterior estimates on disjoint simulator seeds."""
    correct = 0
    binary_brier_sum = 0.0
    multiclass_brier_sum = 0.0
    log_loss_sum = 0.0
    missing_count = 0
    sample_count = 0
    bins = [
        {"count": 0, "predicted": 0.0, "actual": 0}
        for _ in range(CALIBRATION_BINS)
    ]

    for seed in seeds:
        generator = CongestionGenerator(
            model=generator_model,
            seed=seed,
            missing_probability=missing_probability,
            cell_to_segment=cell_to_segment,
        )
        risk_map = RiskMap(
            warehouse,
            model=learned_model,
            cell_to_segment=cell_to_segment,
        )
        for _ in range(steps):
            for position in representatives.values():
                observation = generator.observe(position)
                actual_state = generator.hidden_state_at(position)
                missing_count += observation is None
                risk_map.update(position, observation)
                probabilities = risk_map.probabilities_at(position)

                predicted_risk = (
                    probabilities["CONGESTED"] + probabilities["BLOCKED"]
                )
                actual_congested = int(actual_state != "FREE")
                correct += max(probabilities, key=probabilities.get) == actual_state
                binary_brier_sum += (predicted_risk - actual_congested) ** 2
                multiclass_brier_sum += sum(
                    (
                        probabilities[state]
                        - int(actual_state == state)
                    ) ** 2
                    for state in learned_model.hidden_states
                )
                log_loss_sum += multiclass_log_loss(
                    probabilities,
                    actual_state,
                )
                bin_index = min(
                    int(predicted_risk * CALIBRATION_BINS),
                    CALIBRATION_BINS - 1,
                )
                bins[bin_index]["count"] += 1
                bins[bin_index]["predicted"] += predicted_risk
                bins[bin_index]["actual"] += actual_congested
                sample_count += 1

    metrics: dict[str, object] = {
        "heldout_seeds": seeds,
        "steps_per_segment": steps,
        "segment_count": len(representatives),
        "sample_count": sample_count,
        "missing_count": missing_count,
        "missing_probability": missing_probability,
        "accuracy": correct / sample_count,
        "binary_brier": binary_brier_sum / sample_count,
        "multiclass_brier": multiclass_brier_sum / sample_count,
        "multiclass_log_loss": log_loss_sum / sample_count,
    }
    calibration = [
        {
            "risk_bin_lower": index / CALIBRATION_BINS,
            "risk_bin_upper": (index + 1) / CALIBRATION_BINS,
            "sample_count": values["count"],
            "mean_predicted_risk": (
                values["predicted"] / values["count"]
                if values["count"]
                else None
            ),
            "observed_congestion_rate": (
                values["actual"] / values["count"]
                if values["count"]
                else None
            ),
        }
        for index, values in enumerate(bins)
    ]
    return metrics, calibration


def parameter_errors(learned: HMMModel, truth: HMMModel) -> dict[str, float]:
    """Compute MAE for canonicalized pi, A, and B against simulator truth."""
    pi_error = statistics.mean(
        abs(a - b) for a, b in zip(learned.initial, truth.initial)
    )
    transition_error = statistics.mean(
        abs(learned.transition[i][j] - truth.transition[i][j])
        for i in range(len(truth.hidden_states))
        for j in range(len(truth.hidden_states))
    )
    emission_error = statistics.mean(
        abs(learned.emission[i][j] - truth.emission[i][j])
        for i in range(len(truth.hidden_states))
        for j in range(len(truth.observations))
    )
    return {
        "initial_mae": pi_error,
        "transition_mae": transition_error,
        "emission_mae": emission_error,
        "combined_mae": statistics.mean(
            (pi_error, transition_error, emission_error)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--first-training-seed", type=int, default=101)
    parser.add_argument("--heldout-seeds", type=int, default=10)
    parser.add_argument("--first-heldout-seed", type=int, default=10_001)
    parser.add_argument("--sequence-length", type=int, default=200)
    parser.add_argument("--heldout-steps", type=int, default=200)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--missing-probability",
        type=float,
        default=MISSING_PROBABILITY,
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if min(
        args.training_seeds,
        args.heldout_seeds,
        args.sequence_length,
        args.heldout_steps,
        args.restarts,
        args.max_iterations,
    ) < 1:
        parser.error("seed counts, lengths, restarts, and iterations must be positive")
    if args.first_training_seed < 0 or args.first_heldout_seed < 0:
        parser.error("seed values must be non-negative")
    if args.first_training_seed < args.first_heldout_seed + args.heldout_seeds and (
        args.first_heldout_seed < args.first_training_seed + args.training_seeds
    ):
        parser.error("training and held-out seed ranges must not overlap")
    if not 0.0 <= args.missing_probability <= 1.0:
        parser.error("--missing-probability must be between 0 and 1")
    if args.tolerance < 0.0:
        parser.error("--tolerance must be non-negative")

    warehouse, cell_to_segment, representatives = segment_layout()
    generator_model = default_hmm_model()
    training_seeds = list(
        range(args.first_training_seed, args.first_training_seed + args.training_seeds)
    )
    heldout_seeds = list(
        range(args.first_heldout_seed, args.first_heldout_seed + args.heldout_seeds)
    )
    training_sequences = collect_training_sequences(
        generator_model,
        representatives,
        seeds=training_seeds,
        steps=args.sequence_length,
        missing_probability=args.missing_probability,
    )
    restart_seeds = [args.first_training_seed + 50_000 + i for i in range(args.restarts)]
    training_started = time.perf_counter()
    learned_model, restarts = fit_restarts(
        training_sequences,
        restart_seeds=restart_seeds,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
    )
    total_training_seconds = time.perf_counter() - training_started
    heldout_metrics, calibration = evaluate_heldout(
        learned_model,
        warehouse,
        cell_to_segment,
        representatives,
        seeds=heldout_seeds,
        steps=args.heldout_steps,
        missing_probability=args.missing_probability,
        generator_model=generator_model,
    )
    recovery = parameter_errors(learned_model, generator_model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_output = {
        "hidden_states": list(learned_model.hidden_states),
        "observations": list(learned_model.observations),
        "initial": list(learned_model.initial),
        "transition": [list(row) for row in learned_model.transition],
        "emission": [list(row) for row in learned_model.emission],
        "training": {
            "training_seeds": training_seeds,
            "segments_per_seed": len(representatives),
            "sequence_length": args.sequence_length,
            "missing_probability": args.missing_probability,
            "restart_seeds": restart_seeds,
            "selected_restart": next(
                int(row["restart"])
                for row in restarts
                if row["selected"]
            ),
            "max_iterations": args.max_iterations,
            "tolerance": args.tolerance,
            "total_training_runtime_seconds": total_training_seconds,
        },
    }
    (args.output_dir / "learned_model.json").write_text(
        json.dumps(model_output, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "heldout_metrics.json").write_text(
        json.dumps(
            {**heldout_metrics, "parameter_recovery_mae": recovery},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_restart_path(args.output_dir / "restart_diagnostics.csv", restarts)
    with (args.output_dir / "heldout_calibration.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(calibration[0]))
        writer.writeheader()
        writer.writerows(calibration)
    (args.output_dir / "experiment_notes.txt").write_text(
        "One Baum-Welch fit pools all training-seed/aisle sequences, tying "
        "A, B, and pi across segments. Training uses observations only; "
        "generator hidden states are not passed to the learner. The selected "
        "model is the highest-likelihood converged restart and is then "
        "canonicalized by CLEAR/STUCK emission ordering. Evaluation uses "
        "disjoint seeds. The generator parameters are used only after fitting "
        "to compute synthetic parameter-recovery errors.\n",
        encoding="utf-8",
    )
    print(f"Training sequences: {len(training_sequences)}")
    print(f"Selected model training runtime: {total_training_seconds:.3f} s")
    print(f"Held-out metrics: {heldout_metrics}")
    print(f"Parameter recovery MAE: {recovery}")
    print(f"Results: {args.output_dir.resolve()}")


def write_restart_path(path: Path, rows: list[dict[str, object]]) -> None:
    """Write restart diagnostics as CSV."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
