"""Revalidate the segment HMM with sparse reports on both proposal maps."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from train_evaluate_hmm_segments_m1_c3 import (
    parameter_errors,
    random_initial_model,
    write_restart_path,
)

from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.models import Position
from mapf_warehouse.probabilistic import fit_baum_welch, load_hmm_model
from mapf_warehouse.probabilistic.hmm import canonicalize_states, default_hmm_model
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.simulation.environment import SimulationEnvironment

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "movingai"
MAPPING_DIR = ROOT / "results" / "m3_d5_proposal_maps" / "segment_mappings"
OUTPUT_DIR = ROOT / "results" / "m1_sparse_proposal_maps"
DEFAULT_EVALUATION_MODEL = ROOT / "results" / "hmm_segment_learning_m1_c3" / "learned_model.json"
MAPS = ("warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2")
CALIBRATION_BINS = 10


def read_mapping(path: Path) -> dict[Position, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            (int(row["row"]), int(row["col"])): row["segment_id"]
            for row in csv.DictReader(stream)
        }


def map_inputs(data_dir: Path, mapping_dir: Path):
    inputs = {}
    for name in MAPS:
        warehouse = load_map(data_dir / f"{name}.map")
        mapping = read_mapping(mapping_dir / f"segment_mapping_{name}.csv")
        validate_aisle_segments(warehouse, mapping)
        groups: dict[str, list[Position]] = defaultdict(list)
        for cell, segment in mapping.items():
            groups[segment].append(cell)
        representatives = {key: min(cells) for key, cells in groups.items()}
        inputs[name] = (warehouse, mapping, representatives)
    return inputs


def next_robot_positions(warehouse, positions, previous, rng):
    """Take seeded non-backtracking random-walk steps on traversable cells."""
    result = {}
    next_previous = {}
    for robot_id, position in positions.items():
        neighbors = warehouse.get_neighbors(position)
        choices = [cell for cell in neighbors if cell != previous[robot_id]]
        if not choices:
            choices = neighbors
        target = rng.choice(choices) if choices else position
        result[robot_id] = target
        next_previous[robot_id] = position
    return result, next_previous


def collect_training(
    inputs,
    truth,
    *,
    seeds: list[int],
    steps: int,
    sample_per_map: int,
    robot_count: int,
    missing_probability: float,
):
    sequences = []
    sequence_rows = []
    selected_segments = {}
    training_coverage = {}
    for map_index, (name, (warehouse, mapping, reps)) in enumerate(inputs.items()):
        segment_ids = sorted(reps)
        sample_rng = random.Random(730_001 + map_index)
        selected = sorted(sample_rng.sample(segment_ids, min(sample_per_map, len(segment_ids))))
        selected_segments[name] = selected
        passable = sorted(mapping)
        seed_metrics = []
        for seed in seeds:
            rng = random.Random(seed * 1009 + map_index * 97)
            starts = rng.sample(passable, min(robot_count, len(passable)))
            positions = {f"robot_{i:03d}": cell for i, cell in enumerate(starts)}
            previous = {robot_id: (-1, -1) for robot_id in positions}
            simulation = SimulationEnvironment(
                warehouse, seed=seed + map_index * 1_000_000,
                missing_probability=missing_probability,
                model=truth, cell_to_segment=mapping,
            )
            logs = {segment: [] for segment in selected}
            observed_counts = {segment: 0 for segment in selected}
            eligible_counts = {segment: 0 for segment in selected}
            for tick in range(steps):
                simulation.step(positions)
                for segment in selected:
                    cell = reps[segment]
                    observation = simulation.last_observations[cell]
                    logs[segment].append(observation)
                    observed_counts[segment] += observation is not None
                    eligible_counts[segment] += simulation.last_reporters[segment] is not None
                positions, previous = next_robot_positions(warehouse, positions, previous, rng)
            seed_metrics.append({
                "map": name,
                "seed": seed,
                "segment_count": len(segment_ids),
                "selected_segment_count": len(selected),
                "selected_segments_with_reports": sum(count > 0 for count in observed_counts.values()),
                "selected_segment_ticks_eligible": sum(eligible_counts.values()),
                "selected_segment_reports": sum(observed_counts.values()),
            })
            for segment in selected:
                report_count = observed_counts[segment]
                sequence_rows.append({
                    "map": name,
                    "seed": seed,
                    "segment_id": segment,
                    "report_count": report_count,
                    "eligible_count": eligible_counts[segment],
                    "sequence_length": steps,
                    "included_in_fit": int(report_count >= 3),
                })
                if report_count >= 3:
                    sequences.append(tuple(logs[segment]))
        training_coverage[name] = seed_metrics
    if not sequences:
        raise RuntimeError("No sampled training segment had at least three reports")
    return sequences, sequence_rows, selected_segments, training_coverage


def fit_restarts(sequences, *, seeds, max_iterations, tolerance):
    diagnostics = []
    candidates = []
    for index, seed in enumerate(seeds, start=1):
        started = time.perf_counter()
        result = fit_baum_welch(
            sequences,
            initial_model=random_initial_model(seed),
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        elapsed = time.perf_counter() - started
        likelihood = result.log_likelihood_history[-1]
        try:
            canonical_model = canonicalize_states(result.model)
            identifiable = True
        except ValueError:
            canonical_model = None
            identifiable = False
        diagnostics.append({
            "restart": index,
            "seed": seed,
            "converged": result.converged,
            "states_identifiable": identifiable,
            "iterations": result.iterations,
            "training_log_likelihood": likelihood,
            "runtime_seconds": elapsed,
            "selected": False,
        })
        if canonical_model is not None:
            candidates.append((index, likelihood, canonical_model))
    if not candidates:
        return None, diagnostics
    selected, _, model = max(candidates, key=lambda item: item[1])
    diagnostics[selected - 1]["selected"] = True
    return model, diagnostics


def evaluate(inputs, learned, truth, *, seeds, steps, robot_count, missing_probability):
    state_names = learned.hidden_states
    summary = {}
    calibration_rows = []
    seed_rows = []
    for map_index, (name, (warehouse, mapping, reps)) in enumerate(inputs.items()):
        total = correct = eligible = reports = 0
        binary_brier = multi_brier = log_loss = 0.0
        bins = [{"count": 0, "predicted": 0.0, "actual": 0} for _ in range(CALIBRATION_BINS)]
        per_seed_metrics = []
        for seed in seeds:
            rng = random.Random(seed * 1009 + map_index * 97)
            passable = sorted(mapping)
            starts = rng.sample(passable, min(robot_count, len(passable)))
            positions = {f"robot_{i:03d}": cell for i, cell in enumerate(starts)}
            previous = {robot_id: (-1, -1) for robot_id in positions}
            simulation = SimulationEnvironment(
                warehouse, seed=seed + map_index * 1_000_000,
                missing_probability=missing_probability,
                model=truth, risk_model=learned, cell_to_segment=mapping,
            )
            seed_total = seed_correct = seed_eligible = seed_reports = 0
            seed_brier = seed_multi = seed_log = 0.0
            for _ in range(steps):
                simulation.step(positions)
                for segment, position in reps.items():
                    actual = simulation.last_hidden_states[position]
                    observation = simulation.last_observations[position]
                    eligible_now = simulation.last_reporters[segment] is not None
                    probabilities = simulation.risk_map.probabilities_at(position)
                    predicted = max(probabilities, key=probabilities.get)
                    risk = probabilities["CONGESTED"] + probabilities["BLOCKED"]
                    congested = int(actual != "FREE")
                    seed_correct += predicted == actual
                    seed_brier += (risk - congested) ** 2
                    seed_multi += sum(
                        (probabilities[state] - int(actual == state)) ** 2
                        for state in state_names
                    )
                    seed_log += multiclass_log_loss(probabilities, actual)
                    bin_index = min(int(risk * CALIBRATION_BINS), CALIBRATION_BINS - 1)
                    bins[bin_index]["count"] += 1
                    bins[bin_index]["predicted"] += risk
                    bins[bin_index]["actual"] += congested
                    seed_total += 1
                    seed_eligible += eligible_now
                    seed_reports += observation is not None
                positions, previous = next_robot_positions(warehouse, positions, previous, rng)
            correct += seed_correct
            total += seed_total
            eligible += seed_eligible
            reports += seed_reports
            binary_brier += seed_brier
            multi_brier += seed_multi
            log_loss += seed_log
            row = {
                "map": name,
                "seed": seed,
                "segment_count": len(reps),
                "sample_count": seed_total,
                "eligible_segment_ticks": seed_eligible,
                "reports_received": seed_reports,
                "report_rate": seed_reports / seed_total,
                "accuracy": seed_correct / seed_total,
                "binary_brier": seed_brier / seed_total,
                "multiclass_brier": seed_multi / seed_total,
                "multiclass_log_loss": seed_log / seed_total,
            }
            per_seed_metrics.append(row)
            seed_rows.append(row)
        summary[name] = {
            "map_dimensions": [warehouse.rows, warehouse.cols],
            "passable_cells": len(mapping),
            "segment_count": len(reps),
            "heldout_seeds": seeds,
            "steps_per_seed": steps,
            "sample_count": total,
            "eligible_segment_ticks": eligible,
            "eligible_rate": eligible / total,
            "reports_received": reports,
            "report_rate": reports / total,
            "missing_observation_rate": 1 - reports / total,
            "sensor_dropout_probability_when_eligible": missing_probability,
            "accuracy": correct / total,
            "accuracy_across_seed_sd": statistics.stdev(r["accuracy"] for r in per_seed_metrics) if len(per_seed_metrics) > 1 else 0,
            "binary_brier": binary_brier / total,
            "multiclass_brier": multi_brier / total,
            "multiclass_log_loss": log_loss / total,
        }
        for i, values in enumerate(bins):
            calibration_rows.append({
                "map": name,
                "risk_bin_lower": i / CALIBRATION_BINS,
                "risk_bin_upper": (i + 1) / CALIBRATION_BINS,
                "sample_count": values["count"],
                "mean_predicted_risk": values["predicted"] / values["count"] if values["count"] else "",
                "observed_congestion_rate": values["actual"] / values["count"] if values["count"] else "",
            })
    return summary, calibration_rows, seed_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--mapping-dir", type=Path, default=MAPPING_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--evaluation-model", type=Path, default=DEFAULT_EVALUATION_MODEL)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[201, 202, 203, 204])
    parser.add_argument("--heldout-seeds", type=int, nargs="+", default=[10201, 10202, 10203, 10204, 10205])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--sample-segments-per-map", type=int, default=24)
    parser.add_argument("--robots", type=int, default=20)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    args = parser.parse_args()
    if min(args.steps, args.sample_segments_per_map, args.robots, args.restarts, args.max_iterations) < 1:
        parser.error("steps, sample size, robots, restarts and iterations must be positive")
    if set(args.training_seeds) & set(args.heldout_seeds):
        parser.error("training and held-out seeds must be disjoint")
    if not 0 <= args.missing_probability <= 1:
        parser.error("missing probability must be between 0 and 1")

    inputs = map_inputs(args.data_dir, args.mapping_dir)
    truth = default_hmm_model()
    sequences, sequence_rows, selected, coverage = collect_training(
        inputs, truth, seeds=args.training_seeds, steps=args.steps,
        sample_per_map=args.sample_segments_per_map, robot_count=args.robots,
        missing_probability=args.missing_probability,
    )
    restart_seeds = [90_001 + index for index in range(args.restarts)]
    started = time.perf_counter()
    sparse_fit_model, diagnostics = fit_restarts(
        sequences, seeds=restart_seeds,
        max_iterations=args.max_iterations, tolerance=args.tolerance,
    )
    fit_seconds = time.perf_counter() - started
    # The existing accepted M1 model is evaluated under sparse reports. Sparse
    # fitting is recorded independently and cannot silently replace it.
    evaluation_model = load_hmm_model(args.evaluation_model)
    heldout, calibration, per_seed = evaluate(
        inputs, evaluation_model, truth, seeds=args.heldout_seeds, steps=args.steps,
        robot_count=args.robots, missing_probability=args.missing_probability,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_data = {
        "hidden_states": list(evaluation_model.hidden_states),
        "observations": list(evaluation_model.observations),
        "initial": list(evaluation_model.initial),
        "transition": [list(row) for row in evaluation_model.transition],
        "emission": [list(row) for row in evaluation_model.emission],
    }
    (args.output_dir / "evaluation_model.json").write_text(json.dumps({
        **evaluation_data,
        "metadata": {
            "source": str(args.evaluation_model),
            "fit_on_sparse_proposal_map_reports": False,
            "heldout_seeds": args.heldout_seeds,
            "heldout_steps": args.steps,
            "heldout_robots": args.robots,
            "heldout_missing_probability_when_eligible": args.missing_probability,
        },
    }, indent=2) + "\n", encoding="utf-8")
    if sparse_fit_model is not None:
        (args.output_dir / "sparse_fit_best_model.json").write_text(json.dumps({
            "hidden_states": list(sparse_fit_model.hidden_states),
            "observations": list(sparse_fit_model.observations),
            "initial": list(sparse_fit_model.initial),
            "transition": [list(row) for row in sparse_fit_model.transition],
            "emission": [list(row) for row in sparse_fit_model.emission],
            "parameter_recovery_mae": parameter_errors(sparse_fit_model, truth),
        }, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "heldout_metrics.json").write_text(json.dumps({
        "per_map": heldout,
        "sparse_fit_parameter_recovery_mae": parameter_errors(sparse_fit_model, truth) if sparse_fit_model is not None else None,
        "sparse_fit_identifiable": sparse_fit_model is not None,
        "evaluation_model_source": str(args.evaluation_model),
        "training_configuration": {
            "training_seeds": args.training_seeds,
            "steps": args.steps,
            "robots": args.robots,
            "sample_segments_per_map": args.sample_segments_per_map,
            "selected_segments": selected,
            "training_sequence_count": len(sequences),
            "training_sequence_candidate_count": len(sequence_rows),
            "training_sequence_report_threshold": 3,
            "restart_seeds": restart_seeds,
            "max_iterations": args.max_iterations,
            "tolerance": args.tolerance,
            "missing_probability_when_eligible": args.missing_probability,
            "generator_parameters_used_for_training": False,
        },
        "converged_restarts": sum(bool(row["converged"]) for row in diagnostics),
        "total_restarts": len(diagnostics),
        "training_runtime_seconds": fit_seconds,
        "training_coverage": coverage,
    }, indent=2) + "\n", encoding="utf-8")
    write_restart_path(args.output_dir / "restart_diagnostics.csv", diagnostics)
    write_csv(args.output_dir / "training_sequence_coverage.csv", sequence_rows)
    write_csv(args.output_dir / "heldout_per_seed.csv", per_seed)
    write_csv(args.output_dir / "heldout_calibration.csv", calibration)
    (args.output_dir / "experiment_notes.txt").write_text(
        "Sparse-report proposal-map M1 evaluation. The two original MovingAI "
        "maps and saved D5 aisle mappings were validated for exact passable-cell "
        "coverage. Robots use seeded non-backtracking random walks on valid map "
        "cells. Training attempts a diagnostic shared HMM fit to sampled segment "
        "sequences with at least three received reports; other ticks are None. "
        "Held-out scoring uses the existing M1 C3 model, not the sparse-fit "
        "candidate. Held-out scoring "
        "uses all mapped segments. True hidden states are used only for scoring. "
        "The congestion process is synthetic and matched across maps; random-walk "
        "traffic is a controlled coverage fixture, not task-driven warehouse "
        "traffic. Nonconverged restart outputs are still scored and labeled.\n",
        encoding="utf-8",
    )
    print(f"Training sequences used: {len(sequences)} / {len(sequence_rows)} sampled segment-seed sequences")
    print(f"Training fit runtime: {fit_seconds:.2f}s")
    print(f"Converged restarts: {sum(bool(row['converged']) for row in diagnostics)}/{len(diagnostics)}")
    print(f"Sparse-fit candidate identifiable: {sparse_fit_model is not None}")
    if sparse_fit_model is not None:
        print(f"Sparse-fit parameter recovery MAE: {parameter_errors(sparse_fit_model, truth)}")
    print(json.dumps(heldout, indent=2))
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
