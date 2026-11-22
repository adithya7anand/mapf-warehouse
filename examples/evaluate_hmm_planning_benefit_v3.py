
"""Compare A* planners on paired, pre-generated congestion timelines."""

import csv
import statistics
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation import CongestionGenerator

OUTPUT_DIR = Path("results/hmm_planning_benefit_v3")
SEEDS = range(30)
RISK_WEIGHT = 5.0
OBSERVATION_STEPS = 20
MISSING_PROBABILITY = 0.1

ROWS = 7
COLS = 9
OBSTACLES = {(1, 3), (2, 3), (3, 3), (5, 5), (4, 6)}
START = (3, 0)
GOAL = (3, 8)

HIGH_RISK_CELLS = {
    (2, 4), (3, 4), (4, 4),
    (2, 5), (3, 5), (4, 5),
}

PLANNER_NAMES = (
    "standard_astar",
    "fixed_risk_astar",
    "hmm_risk_astar",
)


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def path_risk(path: list[Position], risk_at) -> float:
    """Sum estimated risks for destination cells, excluding the start."""
    return sum(risk_at(position) for position in path[1:])


def generate_timeline(
    warehouse: Warehouse,
    valid_cells: list[Position],
    seed: int,
    steps: int,
) -> tuple[list[dict[Position, str | None]], list[dict[Position, str]]]:
    """Generate observations and hidden states once for a reproducible seed."""
    generator = CongestionGenerator(
        model=HMMModel(),
        seed=seed,
        missing_probability=MISSING_PROBABILITY,
    )
    observations_by_step = []
    states_by_step = []

    for _ in range(steps):
        observations = {}
        states = {}

        for position in valid_cells:
            observations[position] = generator.observe(position)
            states[position] = generator.hidden_state_at(position)

        observations_by_step.append(observations)
        states_by_step.append(states)

    return observations_by_step, states_by_step


def build_risk_map(
    warehouse: Warehouse,
    valid_cells: list[Position],
    observations_by_step: list[dict[Position, str | None]],
) -> RiskMap:
    """Build planner beliefs from the shared warm-up observations only."""
    risk_map = RiskMap(warehouse, model=HMMModel())

    for observations in observations_by_step[:OBSERVATION_STEPS]:
        for position in valid_cells:
            risk_map.update(position, observations[position])

    return risk_map


def evaluate_path(
    path: list[Position],
    states_by_step: list[dict[Position, str]],
) -> tuple[int, float]:
    """Count congested arrivals on the shared timeline after warm-up."""
    congested = 0

    for move_index, destination in enumerate(path[1:]):
        timeline_index = OBSERVATION_STEPS + move_index
        hidden_state = states_by_step[timeline_index][destination]

        if hidden_state != "FREE":
            congested += 1

    moves = len(path) - 1
    congestion_rate = congested / moves if moves else 0.0
    return congested, congestion_rate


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

    # Enough future steps for any simple path in this finite grid.
    timeline_length = OBSERVATION_STEPS + ROWS * COLS
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        observations, hidden_states = generate_timeline(
            warehouse,
            valid_cells,
            seed,
            timeline_length,
        )

        # All planners receive beliefs derived from identical observations.
        hmm_map = build_risk_map(warehouse, valid_cells, observations)

        planners = {
            "standard_astar": lambda: astar(warehouse, START, GOAL),
            "fixed_risk_astar": lambda risks=fixed_risks: risk_aware_astar(
                warehouse,
                START,
                GOAL,
                risk_at=risks.__getitem__,
                risk_weight=RISK_WEIGHT,
            ),
            "hmm_risk_astar": lambda risk_map=hmm_map: risk_aware_astar(
                warehouse,
                START,
                GOAL,
                risk_at=risk_map.risk,
                risk_weight=RISK_WEIGHT,
            ),
        }

        risk_functions = {
            "standard_astar": lambda position: 0.0,
            "fixed_risk_astar": fixed_risks.__getitem__,
            "hmm_risk_astar": hmm_map.risk,
        }

        for planner_name in PLANNER_NAMES:
            started = time.perf_counter()
            path = planners[planner_name]()
            planning_time_ms = (time.perf_counter() - started) * 1000

            if path is None:
                rows.append({
                    "seed": seed,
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
            predicted_risk = path_risk(path, risk_functions[planner_name])
            congested, congestion_rate = evaluate_path(path, hidden_states)

            rows.append({
                "seed": seed,
                "planner": planner_name,
                "found": True,
                "moves": moves,
                "predicted_cumulative_risk": f"{predicted_risk:.6f}",
                "actual_congested_destinations": congested,
                "actual_congestion_rate": f"{congestion_rate:.6f}",
                "risk_aware_objective": (
                    f"{moves + RISK_WEIGHT * predicted_risk:.6f}"
                ),
                "planning_time_ms": f"{planning_time_ms:.6f}",
            })

    results_path = OUTPUT_DIR / "planning_benefit_results.csv"
    columns = list(rows[0].keys())

    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # Paired per-seed differences: negative means fewer congested arrivals
    # for HMM-risk A* than for standard A* on that seed's timeline.
    by_key = {
        (row["seed"], row["planner"]): row
        for row in rows
    }
    paired_rows = []

    for seed in SEEDS:
        standard = by_key[(seed, "standard_astar")]
        hmm = by_key[(seed, "hmm_risk_astar")]

        if standard["found"] and hmm["found"]:
            paired_rows.append({
                "seed": seed,
                "standard_moves": standard["moves"],
                "hmm_moves": hmm["moves"],
                "standard_congested": standard["actual_congested_destinations"],
                "hmm_congested": hmm["actual_congested_destinations"],
                "congested_difference_hmm_minus_standard": (
                    int(hmm["actual_congested_destinations"])
                    - int(standard["actual_congested_destinations"])
                ),
                "standard_rate": standard["actual_congestion_rate"],
                "hmm_rate": hmm["actual_congestion_rate"],
                "rate_difference_hmm_minus_standard": (
                    float(hmm["actual_congestion_rate"])
                    - float(standard["actual_congestion_rate"])
                ),
            })

    paired_path = OUTPUT_DIR / "paired_seed_comparison.csv"
    with paired_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(paired_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    summary = [
        "HMM PLANNING BENEFIT V3 — PAIRED TIMELINE EXPERIMENT",
        f"Seeds: {list(SEEDS)}",
        f"Warm-up steps: {OBSERVATION_STEPS}",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Start: {START}; Goal: {GOAL}",
        "All planners share the same pre-generated timeline per seed.",
        "Risk beliefs use warm-up observations only.",
        "Hidden states score each destination at its arrival time.",
        "",
        (
            "planner,success_rate,mean_moves,sd_moves,"
            "mean_congested_destinations,mean_congestion_rate,"
            "mean_predicted_risk,mean_planning_time_ms"
        ),
    ]

    for planner_name in PLANNER_NAMES:
        subset = [
            row for row in rows
            if row["planner"] == planner_name and row["found"]
        ]
        summary.append(
            f"{planner_name},{len(subset) / len(SEEDS):.3f},"
            f"{mean([float(r['moves']) for r in subset]):.3f},"
            f"{sample_sd([float(r['moves']) for r in subset]):.3f},"
            f"{mean([float(r['actual_congested_destinations']) for r in subset]):.3f},"
            f"{mean([float(r['actual_congestion_rate']) for r in subset]):.6f},"
            f"{mean([float(r['predicted_cumulative_risk']) for r in subset]):.6f},"
            f"{mean([float(r['planning_time_ms']) for r in subset]):.6f}"
        )

    differences = [
        float(row["rate_difference_hmm_minus_standard"])
        for row in paired_rows
    ]
    count_differences = [
        float(row["congested_difference_hmm_minus_standard"])
        for row in paired_rows
    ]

    summary.extend([
        "",
        "PAIRED HMM MINUS STANDARD A*",
        f"Paired successful seeds: {len(paired_rows)}",
        f"Mean congestion-rate difference: {mean(differences):.6f}",
        f"SD congestion-rate difference: {sample_sd(differences):.6f}",
        f"Mean congested-destination count difference: {mean(count_differences):.3f}",
        "",
        "LIMITATIONS",
        "Synthetic model only; not real warehouse validation.",
        "The fixed-risk map is illustrative and independent of generated states.",
        "Each planner uses one static risk snapshot and does not replan.",
        "Arrival-time scoring uses the same timeline but different paths.",
        "This does not model robot-robot conflicts or travel delays.",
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
