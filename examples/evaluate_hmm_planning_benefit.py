"""Compare standard, fixed-risk, and HMM-risk A* on synthetic congestion."""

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

OUTPUT_DIR = Path("results/hmm_planning_benefit_v1")
SEEDS = range(10)
RISK_WEIGHT = 5.0
OBSERVATION_STEPS = 20

ROWS = 7
COLS = 9
OBSTACLES = {(1, 3), (2, 3), (3, 3), (5, 5), (4, 6)}
START = (3, 0)
GOAL = (3, 8)

HIGH_RISK_CELLS = {
    (2, 4), (3, 4), (4, 4),
    (2, 5), (3, 5), (4, 5),
}


def path_risk(path: list[Position], risk_at) -> float:
    """Sum destination-cell risks, excluding the start cell."""
    return sum(risk_at(position) for position in path[1:])


def actual_congestion(path: list[Position], states: dict[Position, str]) -> int:
    """Count path destinations whose hidden state is not FREE."""
    return sum(states[position] != "FREE" for position in path[1:])

def make_fixed_risk_planner(warehouse, fixed_risks):
    def planner():
        return risk_aware_astar(
            warehouse,
            START,
            GOAL,
            risk_at=fixed_risks.__getitem__,
            risk_weight=RISK_WEIGHT,
        )

    return planner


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

    fixed_risks = {
        position: (
            0.9 if position in HIGH_RISK_CELLS else 0.05
        )
        for position in valid_cells
    }

    # Verify the configured endpoints before running any experiments.
    if not warehouse.is_valid(START) or not warehouse.is_valid(GOAL):
        raise ValueError("Start or goal is not a valid warehouse cell.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        # Use the same generated hidden-state process for all three planners.
        generator = CongestionGenerator(
            model=HMMModel(),
            seed=seed,
            missing_probability=0.1,
        )
        hmm_map = RiskMap(warehouse)

        # Warm up the HMM risk map using observations from this seed.
        for _ in range(OBSERVATION_STEPS):
            for position in valid_cells:
                observation = generator.observe(position)
                hmm_map.update(position, observation)

        # Capture one common evaluation snapshot after the observation period.
        # These hidden states are evaluation ground truth, not planner inputs.
        evaluation_states = {
            position: generator.hidden_state_at(position)
            for position in valid_cells
        }

        risk_functions = {
            "standard_astar": lambda position: 0.0,
            "fixed_risk_astar": lambda position: fixed_risks[position],
            "hmm_risk_astar": hmm_map.risk,
        }
        planners = {
            "standard_astar": lambda: astar(warehouse, START, GOAL),
            "fixed_risk_astar": make_fixed_risk_planner(
                warehouse, fixed_risks
            ),
            "hmm_risk_astar": lambda risk_map=hmm_map: risk_aware_astar(
                warehouse,
                START,
                GOAL,
                risk_at=risk_map.risk,
                risk_weight=RISK_WEIGHT,
            ),
        }


        for name, planner in planners.items():
            started = time.perf_counter()
            path = planner()
            elapsed_ms = (time.perf_counter() - started) * 1000

            if path is None:
                rows.append({
                    "seed": seed,
                    "planner": name,
                    "found": False,
                    "moves": "",
                    "predicted_cumulative_risk": "",
                    "actual_congested_destinations": "",
                    "risk_aware_objective": "",
                    "planning_time_ms": f"{elapsed_ms:.6f}",
                })
                continue

            moves = len(path) - 1
            predicted_risk = path_risk(
                path, risk_functions[name]
            )
            actual_count = actual_congestion(path, evaluation_states)

            rows.append({
                "seed": seed,
                "planner": name,
                "found": True,
                "moves": moves,
                "predicted_cumulative_risk": f"{predicted_risk:.6f}",
                "actual_congested_destinations": actual_count,
                "risk_aware_objective": (
                    f"{moves + RISK_WEIGHT * predicted_risk:.6f}"
                ),
                "planning_time_ms": f"{elapsed_ms:.6f}",
            })

    csv_path = OUTPUT_DIR / "planning_benefit_results.csv"
    columns = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = OUTPUT_DIR / "planning_benefit_summary.txt"
    summary_lines = [
        "HMM PLANNING BENEFIT — SYNTHETIC EXPERIMENT",
        f"Seeds: {list(SEEDS)}",
        f"Observation warm-up steps: {OBSERVATION_STEPS}",
        "Observations per cell may be missing with probability 0.1.",
        f"Risk weight: {RISK_WEIGHT}",
        f"Start: {START}; Goal: {GOAL}",
        "Evaluation states are the simulated hidden states after warm-up.",
        "",
        "Planner summary (successful runs only)",
        (
            "planner,success_rate,mean_moves,mean_predicted_risk,"
            "mean_actual_congested_destinations,mean_planning_time_ms"
        ),
    ]

    for name in (
        "standard_astar",
        "fixed_risk_astar",
        "hmm_risk_astar",
    ):
        subset = [
            row for row in rows
            if row["planner"] == name and row["found"]
        ]
        success_rate = len(subset) / len(SEEDS)

        def mean_numeric(subset, key):
            values = [float(row[key]) for row in subset]
            return statistics.mean(values) if values else float("nan")

        summary_lines.append(
            f"{name},{success_rate:.3f},"
            f"{mean_numeric(subset, 'moves'):.3f},"
            f"{mean_numeric(subset, 'predicted_cumulative_risk'):.6f},"
            f"{mean_numeric(subset, 'actual_congested_destinations'):.3f},"
            f"{mean_numeric(subset, 'planning_time_ms'):.6f}"
        )

    summary_lines.extend([
        "",
        "LIMITATIONS",
        "This is a synthetic experiment, not real warehouse validation.",
        "The fixed-risk map is illustrative and independent of generated states.",
        "Actual congestion counts are a single post-warm-up snapshot, not",
        "the probability of congestion over the full path traversal time.",
        "Planning times are small-run measurements and may be noisy.",
    ])
    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))
    print(f"\nDetailed CSV: {csv_path}")
    print(f"Summary report: {summary_path}")


if __name__ == "__main__":
    main()
