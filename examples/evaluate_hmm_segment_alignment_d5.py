"""Compare segment-aligned HMM training with naive per-cell duplication.

The simulator generates one hidden process per aisle segment and projects its
observation to every cell in that segment. The aligned estimator therefore
receives one observation sequence per segment. The comparison estimator gets
one copy per cell, which is a pseudoreplicated view of the same data.
"""

from __future__ import annotations

import csv
import itertools
import random
import statistics
from pathlib import Path

from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic import HMMModel, fit_baum_welch
from mapf_warehouse.probabilistic.baum_welch import _forward_backward
from mapf_warehouse.simulation import SimulationEnvironment

OUTPUT_DIR = Path("results/hmm_segment_alignment_d5")
DATA_SEEDS = (7, 21, 99)
RESTARTS = 1
SEQUENCE_LENGTH = 100
MAX_ITERATIONS = 1000
TOLERANCE = 1e-6

ROWS = 4
COLS = 8
CELL_TO_SEGMENT = {
    (row, col): f"aisle_{row}"
    for row in range(ROWS)
    for col in range(COLS)
}

TRUE_MODEL = HMMModel(
    initial=(0.70, 0.20, 0.10),
    transition=(
        (0.80, 0.17, 0.03),
        (0.20, 0.65, 0.15),
        (0.10, 0.25, 0.65),
    ),
    emission=(
        (0.85, 0.12, 0.03),
        (0.15, 0.70, 0.15),
        (0.05, 0.15, 0.80),
    ),
)


def collect_sequences(
    environment: SimulationEnvironment,
    steps: int,
) -> tuple[dict[str, tuple[str | None, ...]], dict[Position, tuple[str | None, ...]]]:
    """Collect shared segment sequences and their per-cell projections."""
    segment_observations: dict[str, list[str | None]] = {
        f"aisle_{row}": [] for row in range(ROWS)
    }
    cell_observations: dict[Position, list[str | None]] = {
        position: [] for position in CELL_TO_SEGMENT
    }

    for _ in range(steps):
        environment.step()
        for position, observation in environment.last_observations.items():
            cell_observations[position].append(observation)
        for segment_id in segment_observations:
            member_observations = {
                cell_observations[position][-1]
                for position, mapped_segment in CELL_TO_SEGMENT.items()
                if mapped_segment == segment_id
            }
            if len(member_observations) != 1:
                raise ValueError(
                    f"Cells mapped to {segment_id!r} did not share an observation"
                )
            segment_observations[segment_id].append(
                next(iter(member_observations))
            )

    return (
        {key: tuple(values) for key, values in segment_observations.items()},
        {key: tuple(values) for key, values in cell_observations.items()},
    )


def random_model(seed: int) -> HMMModel:
    rng = random.Random(seed)

    def random_row(size: int) -> tuple[float, ...]:
        values = [rng.uniform(0.1, 1.0) for _ in range(size)]
        total = sum(values)
        return tuple(value / total for value in values)

    state_count = len(TRUE_MODEL.hidden_states)
    observation_count = len(TRUE_MODEL.observations)
    return HMMModel(
        initial=random_row(state_count),
        transition=tuple(random_row(state_count) for _ in range(state_count)),
        emission=tuple(
            random_row(observation_count) for _ in range(state_count)
        ),
    )


def align_model(learned: HMMModel) -> HMMModel:
    """Choose the state permutation with the smallest parameter error."""
    best_model = None
    best_error = float("inf")
    for permutation in itertools.permutations(range(3)):
        initial = tuple(learned.initial[index] for index in permutation)
        transition = tuple(
            tuple(learned.transition[permutation[i]][permutation[j]] for j in range(3))
            for i in range(3)
        )
        emission = tuple(learned.emission[index] for index in permutation)
        error = (
            sum(abs(TRUE_MODEL.initial[i] - initial[i]) for i in range(3)) / 3
            + sum(
                abs(TRUE_MODEL.transition[i][j] - transition[i][j])
                for i in range(3) for j in range(3)
            ) / 9
            + sum(
                abs(TRUE_MODEL.emission[i][j] - emission[i][j])
                for i in range(3) for j in range(3)
            ) / 9
        ) / 3
        if error < best_error:
            best_error = error
            best_model = HMMModel(
                initial=initial,
                transition=transition,
                emission=emission,
            )
    assert best_model is not None
    return best_model


def parameter_mae(model: HMMModel) -> tuple[float, float, float, float]:
    initial_error = sum(
        abs(TRUE_MODEL.initial[i] - model.initial[i]) for i in range(3)
    ) / 3
    transition_error = sum(
        abs(TRUE_MODEL.transition[i][j] - model.transition[i][j])
        for i in range(3) for j in range(3)
    ) / 9
    emission_error = sum(
        abs(TRUE_MODEL.emission[i][j] - model.emission[i][j])
        for i in range(3) for j in range(3)
    ) / 9
    combined_error = (initial_error + transition_error + emission_error) / 3
    return initial_error, transition_error, emission_error, combined_error


def fit_condition(
    sequences: list[tuple[str | None, ...]],
    seed: int,
) -> tuple[HMMModel, float, bool, int]:
    best = None
    for restart in range(RESTARTS):
        result = fit_baum_welch(
            sequences,
            initial_model=random_model(seed + 1000 + restart),
            max_iterations=MAX_ITERATIONS,
            tolerance=TOLERANCE,
        )
        aligned = align_model(result.model)
        log_likelihood = sum(
            _forward_backward(aligned, sequence)[2] for sequence in sequences
        )
        if best is None or log_likelihood > best[1]:
            best = (aligned, log_likelihood, result.converged, result.iterations)
    assert best is not None
    return best


def main() -> None:
    warehouse = Warehouse(rows=ROWS, cols=COLS, obstacles=set())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    parameter_records: dict[str, list[tuple[float, ...]]] = {
        "segment_aligned": [],
        "naive_per_cell": [],
    }

    for data_seed in DATA_SEEDS:
        environment = SimulationEnvironment(
            warehouse=warehouse,
            seed=data_seed,
            model=TRUE_MODEL,
            cell_to_segment=CELL_TO_SEGMENT,
        )
        segment_sequences, cell_sequences_by_position = collect_sequences(
            environment,
            SEQUENCE_LENGTH,
        )
        conditions = {
            "segment_aligned": list(segment_sequences.values()),
            "naive_per_cell": list(cell_sequences_by_position.values()),
        }

        for condition, sequences in conditions.items():
            learned, log_likelihood, converged, iterations = fit_condition(
                sequences,
                data_seed,
            )
            errors = parameter_mae(learned)
            parameter_records[condition].append(errors)
            rows.append({
                "data_seed": data_seed,
                "condition": condition,
                "independent_aisle_processes": len(segment_sequences),
                "training_sequences": len(sequences),
                "sequence_length": SEQUENCE_LENGTH,
                "nominal_observation_count": sum(map(len, sequences)),
                "converged": converged,
                "iterations": iterations,
                "log_likelihood_per_training_observation": (
                    log_likelihood / sum(map(len, sequences))
                ),
                "initial_mae": errors[0],
                "transition_mae": errors[1],
                "emission_mae": errors[2],
                "combined_mae": errors[3],
            })

    csv_path = OUTPUT_DIR / "segment_alignment_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = [
        "D5 — HMM ESTIMATOR ALIGNMENT WITH AISLE SEGMENTS",
        f"Data seeds: {list(DATA_SEEDS)}",
        f"Aisle segments: {ROWS}",
        f"Cells per aisle segment: {COLS}",
        f"Sequence length: {SEQUENCE_LENGTH}",
        f"Restarts per fit: {RESTARTS}",
        "Hidden-state processes are generated once per aisle segment.",
        "Each segment observation is projected to every mapped cell.",
        "The aligned fit uses one trajectory per independent aisle process.",
        "The naive fit treats each cell projection as an independent trajectory.",
        "The naive fit therefore repeats the same segment history per cell.",
        "",
        "condition,mean_training_sequences,mean_nominal_observations,"
        "mean_initial_mae,mean_transition_mae,mean_emission_mae,mean_combined_mae",
    ]
    for condition in ("segment_aligned", "naive_per_cell"):
        subset = [row for row in rows if row["condition"] == condition]
        errors = parameter_records[condition]
        summary.append(
            f"{condition},"
            f"{statistics.mean(float(row['training_sequences']) for row in subset):.1f},"
            f"{statistics.mean(float(row['nominal_observation_count']) for row in subset):.1f},"
            f"{statistics.mean(error[0] for error in errors):.6f},"
            f"{statistics.mean(error[1] for error in errors):.6f},"
            f"{statistics.mean(error[2] for error in errors):.6f},"
            f"{statistics.mean(error[3] for error in errors):.6f}"
        )

    summary.extend([
        "",
        f"Converged fits: {sum(bool(row['converged']) for row in rows)}/{len(rows)}",
        "",
        "INTERPRETATION",
        "Repeated cell projections do not add independent HMM evidence.",
        "Parameter estimates can remain similar because the repeated sequences are exact copies.",
        "Counting projected cells as independent trajectories inflates nominal sample size.",
        "Train and report uncertainty at the aisle-segment level when cells share a process.",
        "",
        "LIMITATIONS",
        "Synthetic data generated from the same HMM family used for fitting.",
        "The warehouse uses four equal-length aisle segments and no missing observations.",
        "This experiment studies training-unit alignment, not route performance.",
    ])
    summary_path = OUTPUT_DIR / "segment_alignment_summary.txt"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nDetailed CSV: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
