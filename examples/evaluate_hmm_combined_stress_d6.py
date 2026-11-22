"""Evaluate combined missingness, congestion, and model-mismatch stress."""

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

OUTPUT_DIR = Path("results/hmm_combined_stress_d6")
SEEDS = range(30)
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

MEDIUM_MODEL = HMMModel()
LOW_MODEL = HMMModel(
    transition=(
        (0.90, 0.08, 0.02),
        (0.35, 0.55, 0.10),
        (0.30, 0.25, 0.45),
    ),
)
HIGH_MODEL = HMMModel(
    transition=(
        (0.60, 0.30, 0.10),
        (0.10, 0.75, 0.15),
        (0.05, 0.20, 0.75),
    ),
)

# The matched high-stress condition isolates the impact of high congestion and
# missingness. The combined condition adds a severe low-intensity assumption.
SCENARIOS = {
    "baseline_matched": {
        "true_model": MEDIUM_MODEL,
        "risk_model": MEDIUM_MODEL,
        "missing_probability": 0.1,
    },
    "high_stress_matched": {
        "true_model": HIGH_MODEL,
        "risk_model": HIGH_MODEL,
        "missing_probability": 0.5,
    },
    "combined_stress_underestimate": {
        "true_model": HIGH_MODEL,
        "risk_model": LOW_MODEL,
        "missing_probability": 0.5,
    },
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
    scenario_name: str,
    planner_name: str,
    fixed_risks: dict[Position, float],
) -> dict[str, object]:
    scenario = SCENARIOS[scenario_name]
    true_model = scenario["true_model"]
    risk_model = scenario["risk_model"]
    missing_probability = float(scenario["missing_probability"])
    environment = SimulationEnvironment(
        warehouse=warehouse,
        seed=seed,
        missing_probability=missing_probability,
        model=true_model,
        risk_model=risk_model,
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
            "scenario": scenario_name,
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
        "scenario": scenario_name,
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


def summarize(scenario_name: str, rows: list[dict[str, object]]) -> list[str]:
    scenario = SCENARIOS[scenario_name]
    true_model = scenario["true_model"]
    risk_model = scenario["risk_model"]
    summary = [
        f"D6.6 COMBINED STRESS — {scenario_name.upper()}",
        f"Seeds: {list(SEEDS)}",
        f"Missing observation probability: {scenario['missing_probability']}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Observation warm-up steps: {OBSERVATION_STEPS}",
        f"True model stationary non-FREE occupancy: {stationary_non_free(true_model):.6f}",
        f"Assumed model stationary non-FREE occupancy: {stationary_non_free(risk_model):.6f}",
        "The HMM risk estimator uses the scenario's assumed model.",
        "Each planner replays the same seeded scenario independently.",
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
        "D6.6 compares a baseline, matched high stress, and combined mismatch stress.",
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

    for scenario_name in SCENARIOS:
        rows = [
            run_episode(
                warehouse,
                seed,
                scenario_name,
                planner_name,
                fixed_risks,
            )
            for seed in SEEDS
            for planner_name in PLANNERS
        ]
        all_rows.extend(rows)
        csv_path = OUTPUT_DIR / f"{scenario_name}_results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summary_lines = summarize(scenario_name, rows)
        summary_path = OUTPUT_DIR / f"{scenario_name}_summary.txt"
        summary_path.write_text(
            "\n".join(summary_lines) + "\n",
            encoding="utf-8",
        )
        print("\n".join(summary_lines))
        print(f"\nDetailed CSV: {csv_path}")
        print(f"Summary report: {summary_path}")

    combined_path = OUTPUT_DIR / "all_combined_stress_results.csv"
    with combined_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    comparison = [
        "D6.6 COMBINED STRESS COMPARISON",
        f"Risk weight: {RISK_WEIGHT}",
        f"Observation warm-up steps: {OBSERVATION_STEPS}",
        f"Seeds per setting: {len(SEEDS)}",
        "The combined stress adds an underestimating HMM to high congestion and 50% missing observations.",
        "The matched high-stress condition isolates the added model-mismatch effect.",
        "",
        ("scenario,missing_probability,true_non_free_occupancy,"
        "assumed_non_free_occupancy,planner,success_rate,mean_moves,"
        "mean_congestion_rate,mean_predicted_risk,mean_planning_time_ms"),
    ]
    for scenario_name, scenario in SCENARIOS.items():
        for planner_name in PLANNERS:
            subset = [
                row for row in all_rows
                if row["scenario"] == scenario_name and row["planner"] == planner_name
            ]
            successful = [row for row in subset if row["found"]]
            comparison.append(
                f"{scenario_name},{scenario['missing_probability']:.1f},"
                f"{stationary_non_free(scenario['true_model']):.6f},"
                f"{stationary_non_free(scenario['risk_model']):.6f},"
                f"{planner_name},{len(successful) / len(subset):.3f},"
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
    comparison_path = OUTPUT_DIR / "combined_stress_summary.txt"
    comparison_path.write_text("\n".join(comparison) + "\n", encoding="utf-8")
    print(f"\nCross-scenario summary: {comparison_path}")


if __name__ == "__main__":
    main()
