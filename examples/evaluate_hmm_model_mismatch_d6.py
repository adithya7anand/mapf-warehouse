"""Evaluate HMM planning when the assumed model differs from reality."""

from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation import SimulationEnvironment

OUTPUT_DIR = Path("results/hmm_model_mismatch_d6")
SEEDS = range(30)
MISSING_PROBABILITY = 0.1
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
CELL_TO_SEGMENT = {
    position: "central_congestion_zone"
    for position in HIGH_RISK_CELLS
}
PLANNERS = ("standard_astar", "fixed_risk_astar", "hmm_risk_astar")

# The true process remains medium/default for every condition. The estimator
# either matches it or uses a low/high transition model from D6.4.
TRUE_MODEL = HMMModel()
ASSUMED_MODELS = {
    "underestimates_congestion": HMMModel(
        transition=(
            (0.90, 0.08, 0.02),
            (0.35, 0.55, 0.10),
            (0.30, 0.25, 0.45),
        ),
    ),
    "matched": TRUE_MODEL,
    "overestimates_congestion": HMMModel(
        transition=(
            (0.60, 0.30, 0.10),
            (0.10, 0.75, 0.15),
            (0.05, 0.20, 0.75),
        ),
    ),
}


def mean_numeric(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.mean(values) if values else float("nan")


def stdev_numeric(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def stationary_non_free(model: HMMModel) -> float:
    distribution = tuple(model.initial)
    for _ in range(10000):
        updated = tuple(
            sum(distribution[i] * model.transition[i][j] for i in range(3))
            for j in range(3)
        )
        if max(abs(updated[i] - distribution[i]) for i in range(3)) < 1e-12:
            distribution = updated
            break
        distribution = updated
    return distribution[1] + distribution[2]


def run_episode(
    warehouse: Warehouse,
    seed: int,
    mismatch: str,
    planner_name: str,
    fixed_risks: dict[Position, float],
) -> dict[str, object]:
    environment = SimulationEnvironment(
        warehouse=warehouse,
        seed=seed,
        missing_probability=MISSING_PROBABILITY,
        model=TRUE_MODEL,
        risk_model=ASSUMED_MODELS[mismatch],
        cell_to_segment=CELL_TO_SEGMENT,
    )
    for _ in range(OBSERVATION_STEPS):
        environment.step()

    if planner_name == "standard_astar":
        risk_at = lambda position: 0.0
        planner = lambda: astar(warehouse, START, GOAL)
    elif planner_name == "fixed_risk_astar":
        risk_at = fixed_risks.__getitem__
        planner = lambda: risk_aware_astar(
            warehouse,
            START,
            GOAL,
            risk_at=risk_at,
            risk_weight=RISK_WEIGHT,
        )
    else:
        risk_at = environment.risk_map.risk
        planner = lambda: risk_aware_astar(
            warehouse,
            START,
            GOAL,
            risk_at=risk_at,
            risk_weight=RISK_WEIGHT,
        )

    started = time.perf_counter()
    path = planner()
    planning_time_ms = (time.perf_counter() - started) * 1000
    if not path:
        return {
            "seed": seed,
            "mismatch": mismatch,
            "planner": planner_name,
            "found": False,
            "moves": "",
            "predicted_cumulative_risk": "",
            "actual_congested_destinations": "",
            "actual_congestion_rate": "",
            "planning_time_ms": f"{planning_time_ms:.6f}",
        }

    moves = len(path) - 1
    predicted_risk = sum(risk_at(position) for position in path[1:])
    congested_destinations = 0
    for destination in path[1:]:
        environment.step()
        if environment.last_hidden_states[destination] != "FREE":
            congested_destinations += 1

    return {
        "seed": seed,
        "mismatch": mismatch,
        "planner": planner_name,
        "found": True,
        "moves": moves,
        "predicted_cumulative_risk": f"{predicted_risk:.6f}",
        "actual_congested_destinations": congested_destinations,
        "actual_congestion_rate": (
            f"{congested_destinations / moves:.6f}" if moves else "0.000000"
        ),
        "planning_time_ms": f"{planning_time_ms:.6f}",
    }


def summarize(mismatch: str, rows: list[dict[str, object]]) -> list[str]:
    assumed_model = ASSUMED_MODELS[mismatch]
    summary = [
        f"D6.5 HMM MODEL MISMATCH — {mismatch.upper()}",
        f"Seeds: {list(SEEDS)}",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Observation warm-up steps: {OBSERVATION_STEPS}",
        f"True model stationary non-FREE occupancy: {stationary_non_free(TRUE_MODEL):.6f}",
        ("Assumed model stationary non-FREE occupancy: "
        f"{stationary_non_free(assumed_model):.6f}"),
        "The true congestion process stays at the medium/default model.",
        "Only the HMM risk estimator's assumed transition model varies.",
        "The fixed-risk and standard planners replay the same true scenarios.",
        "Planning uses a static risk snapshot after warm-up.",
        "The whole grid advances one step per route move.",
        "Congestion counts non-FREE destination states at arrival.",
        "",
        ("planner,success_rate,mean_moves,sd_moves,mean_congested_destinations,"
        "mean_congestion_rate,mean_predicted_risk,mean_planning_time_ms"),
    ]
    for planner_name in PLANNERS:
        subset = [
            row for row in rows
            if row["planner"] == planner_name and row["found"]
        ]
        summary.append(
            f"{planner_name},{len(subset) / len(SEEDS):.3f},"
            f"{mean_numeric(subset, 'moves'):.3f},"
            f"{stdev_numeric(subset, 'moves'):.3f},"
            f"{mean_numeric(subset, 'actual_congested_destinations'):.3f},"
            f"{mean_numeric(subset, 'actual_congestion_rate'):.6f},"
            f"{mean_numeric(subset, 'predicted_cumulative_risk'):.6f},"
            f"{mean_numeric(subset, 'planning_time_ms'):.6f}"
        )
    summary.extend([
        "",
        "LIMITATIONS",
        "Synthetic simulation; one layout and one start-goal task are evaluated.",
        "Mismatch varies transition assumptions; emission assumptions stay fixed.",
        "The planner does not replan during route execution.",
        "This experiment does not model robot-robot conflicts or delays.",
        "Planning-time measurements may be noisy.",
    ])
    return summary


def main() -> None:
    warehouse = Warehouse(rows=ROWS, cols=COLS, obstacles=set(OBSTACLES))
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []

    for mismatch in ASSUMED_MODELS:
        rows = [
            run_episode(
                warehouse,
                seed,
                mismatch,
                planner_name,
                fixed_risks,
            )
            for seed in SEEDS
            for planner_name in PLANNERS
        ]
        all_rows.extend(rows)
        csv_path = OUTPUT_DIR / f"{mismatch}_results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summary_lines = summarize(mismatch, rows)
        summary_path = OUTPUT_DIR / f"{mismatch}_summary.txt"
        summary_path.write_text(
            "\n".join(summary_lines) + "\n",
            encoding="utf-8",
        )
        print("\n".join(summary_lines))
        print(f"\nDetailed CSV: {csv_path}")
        print(f"Summary report: {summary_path}")

    combined_path = OUTPUT_DIR / "all_mismatch_results.csv"
    with combined_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    comparison = [
        "D6.5 HMM MODEL MISMATCH COMPARISON",
        "True congestion process: medium/default HMM.",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Observation warm-up steps: {OBSERVATION_STEPS}",
        f"Seeds per setting: {len(SEEDS)}",
        "Only the estimator's transition model varies; emission assumptions stay fixed.",
        "",
        ("mismatch,assumed_stationary_non_free_occupancy,planner,success_rate,"
        "mean_moves,mean_congestion_rate,mean_predicted_risk,mean_planning_time_ms"),
    ]
    for mismatch, model in ASSUMED_MODELS.items():
        occupancy = stationary_non_free(model)
        for planner_name in PLANNERS:
            subset = [
                row for row in all_rows
                if row["mismatch"] == mismatch and row["planner"] == planner_name
            ]
            successful = [row for row in subset if row["found"]]
            comparison.append(
                f"{mismatch},{occupancy:.6f},{planner_name},"
                f"{len(successful) / len(subset):.3f},"
                f"{mean_numeric(successful, 'moves'):.3f},"
                f"{mean_numeric(successful, 'actual_congestion_rate'):.6f},"
                f"{mean_numeric(successful, 'predicted_cumulative_risk'):.6f},"
                f"{mean_numeric(successful, 'planning_time_ms'):.6f}"
            )
    comparison.extend([
        "",
        "LIMITATIONS",
        "Synthetic simulation; results are descriptive across 30 seeds.",
        "One warehouse layout and one route are evaluated.",
        "No statistical significance test is included.",
    ])
    comparison_path = OUTPUT_DIR / "model_mismatch_summary.txt"
    comparison_path.write_text("\n".join(comparison) + "\n", encoding="utf-8")
    print(f"\nCross-mismatch summary: {comparison_path}")


if __name__ == "__main__":
    main()
