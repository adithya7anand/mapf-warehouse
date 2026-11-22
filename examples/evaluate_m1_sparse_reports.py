"""Revalidate segment HMM estimation with robot-proximity sparse reports.

The simulator advances all eight aisle processes each tick. Two deterministic
robots patrol the warehouse perimeter; only segments within Manhattan distance
one of a robot can emit a report. Baum-Welch receives None for all other
segment/tick pairs. Training and held-out seeds are disjoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from train_evaluate_hmm_segments_m1_c3 import (
    parameter_errors,
    random_initial_model,
    segment_layout,
    write_restart_path,
)

from mapf_warehouse.probabilistic import fit_baum_welch
from mapf_warehouse.probabilistic.hmm import (
    canonicalize_states,
    default_hmm_model,
)
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.simulation.environment import SimulationEnvironment

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "m1_sparse_report_revalidation"
ROWS = 5
COLS = 8
MISSING_PROBABILITY = 0.1
CALIBRATION_BINS = 10


def perimeter_path() -> list[tuple[int, int]]:
    """Return a continuous perimeter patrol cycle for a 5x8 open warehouse."""
    top = [(0, col) for col in range(COLS)]
    right = [(row, COLS - 1) for row in range(1, ROWS)]
    bottom = [(ROWS - 1, col) for col in range(COLS - 2, -1, -1)]
    left = [(row, 0) for row in range(ROWS - 2, 0, -1)]
    return top + right + bottom + left


def robot_positions(tick: int, seed: int) -> dict[str, tuple[int, int]]:
    """Two deterministic patrol robots, initialized at seed-specific offsets."""
    route = perimeter_path()
    offset = seed % len(route)
    return {
        f"robot_{index}": route[(tick + offset + index * (len(route) // 2)) % len(route)]
        for index in range(2)
    }


def collect_sparse_sequences(
    model,
    cell_to_segment,
    representatives,
    *,
    seeds: list[int],
    steps: int,
    missing_probability: float,
):
    """Collect only simulator-provided reports; omitted ticks remain None."""
    sequences = []
    for seed in seeds:
        simulation = SimulationEnvironment(
            segment_layout()[0], seed=seed,
            missing_probability=missing_probability,
            model=model, cell_to_segment=cell_to_segment,
        )
        logs = {segment: [] for segment in representatives}
        for tick in range(steps):
            simulation.step(robot_positions(tick, seed))
            for segment, position in representatives.items():
                logs[segment].append(simulation.last_observations[position])
        sequences.extend(tuple(log) for log in logs.values())
    return sequences


def evaluate_sparse(
    learned_model,
    warehouse,
    cell_to_segment,
    representatives,
    *,
    seeds: list[int],
    steps: int,
    missing_probability: float,
    generator_model,
):
    """Evaluate posterior quality and distinguish proximity gaps from dropout."""
    state_names = learned_model.hidden_states
    samples = correct = 0
    brier_binary = brier_multi = log_loss = 0.0
    eligible_count = report_count = 0
    bins = [{"count": 0, "predicted": 0.0, "actual": 0} for _ in range(CALIBRATION_BINS)]
    per_seed = []

    for seed in seeds:
        simulation = SimulationEnvironment(
            warehouse, seed=seed, missing_probability=missing_probability,
            model=generator_model, risk_model=learned_model,
            cell_to_segment=cell_to_segment,
        )
        seed_correct = seed_samples = seed_eligible = seed_reports = 0
        for tick in range(steps):
            simulation.step(robot_positions(tick, seed))
            for position in representatives.values():
                actual = simulation.last_hidden_states[position]
                observation = simulation.last_observations[position]
                reporter = simulation.last_reporters[cell_to_segment[position]]
                seed_eligible += reporter is not None
                seed_reports += observation is not None
                probabilities = simulation.risk_map.probabilities_at(position)
                predicted = max(probabilities, key=probabilities.get)
                risk = probabilities["CONGESTED"] + probabilities["BLOCKED"]
                congested = int(actual != "FREE")
                seed_correct += predicted == actual
                brier_binary += (risk - congested) ** 2
                brier_multi += sum(
                    (probabilities[state] - int(actual == state)) ** 2
                    for state in state_names
                )
                log_loss += multiclass_log_loss(probabilities, actual)
                bin_index = min(int(risk * CALIBRATION_BINS), CALIBRATION_BINS - 1)
                bins[bin_index]["count"] += 1
                bins[bin_index]["predicted"] += risk
                bins[bin_index]["actual"] += congested
                seed_samples += 1
        per_seed.append({
            "seed": seed,
            "sample_count": seed_samples,
            "accuracy": seed_correct / seed_samples,
            "eligible_segment_ticks": seed_eligible,
            "reports_received": seed_reports,
        })
        samples += seed_samples
        correct += seed_correct
        eligible_count += seed_eligible
        report_count += seed_reports

    calibration = [{
        "risk_bin_lower": i / CALIBRATION_BINS,
        "risk_bin_upper": (i + 1) / CALIBRATION_BINS,
        "sample_count": b["count"],
        "mean_predicted_risk": b["predicted"] / b["count"] if b["count"] else "",
        "observed_congestion_rate": b["actual"] / b["count"] if b["count"] else "",
    } for i, b in enumerate(bins)]
    metrics = {
        "heldout_seeds": seeds,
        "steps_per_segment": steps,
        "segment_count": len(representatives),
        "robot_count": 2,
        "sample_count": samples,
        "eligible_segment_ticks": eligible_count,
        "eligible_rate": eligible_count / samples,
        "reports_received": report_count,
        "report_rate": report_count / samples,
        "missing_observation_rate": 1.0 - report_count / samples,
        "sensor_dropout_probability_when_eligible": missing_probability,
        "accuracy": correct / samples,
        "binary_brier": brier_binary / samples,
        "multiclass_brier": brier_multi / samples,
        "multiclass_log_loss": log_loss / samples,
        "mean_seed_accuracy": statistics.mean(r["accuracy"] for r in per_seed),
    }
    return metrics, calibration, per_seed


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_best_restart(sequences, *, seeds, max_iterations, tolerance):
    """Fit every restart and retain best likelihood, including nonconverged runs."""
    diagnostics = []
    candidates = []
    for index, seed in enumerate(seeds, start=1):
        start = time.perf_counter()
        result = fit_baum_welch(
            sequences,
            initial_model=random_initial_model(seed),
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        runtime = time.perf_counter() - start
        likelihood = result.log_likelihood_history[-1]
        diagnostics.append({
            "restart": index,
            "seed": seed,
            "converged": result.converged,
            "iterations": result.iterations,
            "training_log_likelihood": likelihood,
            "runtime_seconds": runtime,
            "selected": False,
        })
        candidates.append((index, likelihood, result.model))
    selected, _, model = max(candidates, key=lambda item: item[1])
    diagnostics[selected - 1]["selected"] = True
    return canonicalize_states(model), diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--first-training-seed", type=int, default=101)
    parser.add_argument("--heldout-seeds", type=int, default=10)
    parser.add_argument("--first-heldout-seed", type=int, default=10001)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=1000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--missing-probability", type=float, default=MISSING_PROBABILITY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.training_seeds, args.heldout_seeds, args.steps, args.restarts, args.max_iterations) < 1:
        parser.error("seed counts, steps, restarts and iterations must be positive")
    training_seeds = list(range(args.first_training_seed, args.first_training_seed + args.training_seeds))
    heldout_seeds = list(range(args.first_heldout_seed, args.first_heldout_seed + args.heldout_seeds))
    if set(training_seeds) & set(heldout_seeds):
        parser.error("training and held-out seeds must be disjoint")
    if not 0 <= args.missing_probability <= 1:
        parser.error("missing probability must be between 0 and 1")

    warehouse, mapping, representatives = segment_layout()
    truth = default_hmm_model()
    sequences = collect_sparse_sequences(
        truth, mapping, representatives, seeds=training_seeds,
        steps=args.steps, missing_probability=args.missing_probability,
    )
    restart_seeds = [args.first_training_seed + 50000 + i for i in range(args.restarts)]
    started = time.perf_counter()
    model, restart_diagnostics = fit_best_restart(
        sequences, seeds=restart_seeds,
        max_iterations=args.max_iterations, tolerance=args.tolerance,
    )
    training_seconds = time.perf_counter() - started
    metrics, calibration, per_seed = evaluate_sparse(
        model, warehouse, mapping, representatives,
        seeds=heldout_seeds, steps=args.steps,
        missing_probability=args.missing_probability, generator_model=truth,
    )
    recovery = parameter_errors(canonicalize_states(model), truth)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "learned_model.json").write_text(json.dumps({
        "hidden_states": list(model.hidden_states),
        "observations": list(model.observations),
        "initial": list(model.initial),
        "transition": [list(row) for row in model.transition],
        "emission": [list(row) for row in model.emission],
        "metadata": {
            "training_seeds": training_seeds,
            "heldout_seeds": heldout_seeds,
            "steps_per_seed_segment": args.steps,
            "segments": list(representatives),
            "robots": 2,
            "patrol": "continuous perimeter loop, seed-specific offset, second robot half-loop offset",
            "eligibility": "within Manhattan distance 1 of any segment cell",
            "missing_probability_when_eligible": args.missing_probability,
            "restart_seeds": restart_seeds,
            "max_iterations": args.max_iterations,
            "tolerance": args.tolerance,
            "training_runtime_seconds": training_seconds,
            "generator_parameters_used_for_training": False,
        },
    }, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "heldout_metrics.json").write_text(json.dumps({
        **metrics, "parameter_recovery_mae": recovery,
        "per_seed_accuracy_sd": statistics.stdev(r["accuracy"] for r in per_seed),
    }, indent=2) + "\n", encoding="utf-8")
    write_restart_path(args.output_dir / "restart_diagnostics.csv", restart_diagnostics)
    write_csv(args.output_dir / "heldout_calibration.csv", calibration)
    write_csv(args.output_dir / "heldout_per_seed.csv", per_seed)
    (args.output_dir / "experiment_notes.txt").write_text(
        "Sparse-report M1 revalidation. Two deterministic robots patrol a 5x8 "
        "open warehouse perimeter; their seed-specific offsets replay exactly. "
        "A segment is eligible when a robot is within Manhattan distance 1 of "
        "any traversable cell in that segment. At most one report is sampled "
        "per segment per tick by the simulator. Sensor dropout is applied only "
        "when eligible; no eligible robot and dropped reports both enter the "
        "learner as None. Training uses observation sequences only. Hidden state "
        "is read only during held-out scoring. Results are synthetic and do not "
        "establish real-warehouse calibration. The patrol is a controlled "
        "coverage fixture, not task-driven robot traffic.\n",
        encoding="utf-8",
    )
    print(f"Training sequences: {len(sequences)} ({len(training_seeds)} seeds x {len(representatives)} segments)")
    print(f"Training runtime: {training_seconds:.3f} s")
    print(f"Held-out metrics: {metrics}")
    print(f"Parameter recovery MAE: {recovery}")
    print(f"Converged restarts: {sum(bool(r['converged']) for r in restart_diagnostics)}/{len(restart_diagnostics)}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
