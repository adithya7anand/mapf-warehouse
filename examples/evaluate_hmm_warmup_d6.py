"""Evaluate HMM planning sensitivity to observation warm-up duration."""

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

OUTPUT_DIR = Path("results/hmm_warmup_d6")
SEEDS = range(30)
MISSING_PROBABILITY = 0.1
RISK_WEIGHT = 5.0
WARMUP_DURATIONS = (0, 5, 10, 20, 40)
COMMON_PRE_ROLL_STEPS = max(WARMUP_DURATIONS)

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


def mean_numeric(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.mean(values) if values else float("nan")


def stdev_numeric(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def run_episode(
    warehouse: Warehouse,
    seed: int,
    warmup_steps: int,
    planner_name: str,
    valid_cells: list[Position],
    fixed_risks: dict[Position, float],
) -> dict[str, object]:
    """Run one planner on its own replay of a seeded scenario."""
    environment = SimulationEnvironment(
        warehouse=warehouse,
        seed=seed,
        missing_probability=MISSING_PROBABILITY,
        model=HMMModel(),
        cell_to_segment=CELL_TO_SEGMENT,
    )
    observation_history = []
    for _ in range(COMMON_PRE_ROLL_STEPS):
        environment.step()
        observation_history.append(environment.last_observations.copy())

    # Start every condition at the same hidden-state time. Give the HMM only
    # the requested number of most recent observations, once per segment.
    environment.risk_map.reset()
    representatives: dict[object, Position] = {}
    for position in valid_cells:
        segment_id = CELL_TO_SEGMENT.get(position, position)
        representatives.setdefault(segment_id, position)
    if warmup_steps:
        for frame in observation_history[-warmup_steps:]:
            for position in representatives.values():
                environment.risk_map.update(position, frame[position])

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
            "warmup_steps": warmup_steps,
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
        "warmup_steps": warmup_steps,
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


def summarize(warmup_steps: int, rows: list[dict[str, object]]) -> list[str]:
    summary = [
        f"D6.3 HMM WARM-UP SENSITIVITY — {warmup_steps} STEPS",
        f"Seeds: {list(SEEDS)}",
        f"Observation warm-up steps: {warmup_steps}",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Start: {START}; Goal: {GOAL}",
        "Each planner replays the same seeded scenario independently.",
        "Each planner has a private HMM belief map.",
        f"All settings start from the same {COMMON_PRE_ROLL_STEPS}-step scenario state.",
        "The HMM receives the requested number of most recent observations.",
        "Planning uses one static risk snapshot after observation history.",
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
        "Synthetic simulation; not real warehouse validation.",
        "One layout and one start-goal task are evaluated.",
        "The model and true congestion process are matched.",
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

    for warmup_steps in WARMUP_DURATIONS:
        rows = [
            run_episode(
                warehouse,
                seed,
                warmup_steps,
                planner_name,
                valid_cells,
                fixed_risks,
            )
            for seed in SEEDS
            for planner_name in PLANNERS
        ]
        all_rows.extend(rows)
        csv_path = OUTPUT_DIR / f"warmup_{warmup_steps}_results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summary_lines = summarize(warmup_steps, rows)
        summary_path = OUTPUT_DIR / f"warmup_{warmup_steps}_summary.txt"
        summary_path.write_text(
            "\n".join(summary_lines) + "\n",
            encoding="utf-8",
        )
        print("\n".join(summary_lines))
        print(f"\nDetailed CSV: {csv_path}")
        print(f"Summary report: {summary_path}")

    combined_path = OUTPUT_DIR / "all_warmup_results.csv"
    with combined_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    comparison = [
        "D6.3 HMM WARM-UP DURATION COMPARISON",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Seeds per setting: {len(SEEDS)}",
        f"Common scenario time: {COMMON_PRE_ROLL_STEPS} steps",
        "The D6.3 20-step row is not a direct replication of D6.2's 20-step run.",
        "",
        ("warmup_steps,planner,success_rate,mean_moves,mean_congestion_rate,"
        "mean_predicted_risk,mean_planning_time_ms"),
    ]
    for warmup_steps in WARMUP_DURATIONS:
        for planner_name in PLANNERS:
            subset = [
                row for row in all_rows
                if row["warmup_steps"] == warmup_steps
                and row["planner"] == planner_name
            ]
            successful = [row for row in subset if row["found"]]
            comparison.append(
                f"{warmup_steps},{planner_name},"
                f"{len(successful) / len(subset):.3f},"
                f"{mean_numeric(successful, 'moves'):.3f},"
                f"{mean_numeric(successful, 'actual_congestion_rate'):.6f},"
                f"{mean_numeric(successful, 'predicted_cumulative_risk'):.6f},"
                f"{mean_numeric(successful, 'planning_time_ms'):.6f}"
            )
    comparison.extend([
        "",
        "LIMITATIONS",
        "Synthetic simulation; one warehouse layout and one route.",
        "Model and true congestion process are matched.",
        f"All settings start from the same {COMMON_PRE_ROLL_STEPS}-step scenario state.",
        "The HMM receives only the requested recent observation history.",
        "Results are descriptive across 30 seeds; no significance test is included.",
    ])
    comparison_path = OUTPUT_DIR / "warmup_sensitivity_summary.txt"
    comparison_path.write_text("\n".join(comparison) + "\n", encoding="utf-8")
    print(f"\nCross-duration summary: {comparison_path}")


if __name__ == "__main__":
    main()
