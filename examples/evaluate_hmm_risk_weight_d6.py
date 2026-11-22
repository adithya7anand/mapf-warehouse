
"""Compare A* planners using time-stepped synthetic congestion."""

import csv
import statistics
import time
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation import SimulationEnvironment

OUTPUT_DIR = Path("results/hmm_risk_weight_d6")
SEEDS = range(30)
RISK_WEIGHT = 5.0
OBSERVATION_STEPS = 20
MISSING_PROBABILITIES = (0.1,)

RISK_WEIGHTS = (1.0, 3.0, 5.0, 8.0, 10.0)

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


def path_risk(path: list[Position], risk_at) -> float:
    """Sum destination-cell risks, excluding the start cell."""
    return sum(risk_at(position) for position in path[1:])


def mean_numeric(rows: list[dict], key: str) -> float:
    """Calculate a mean for a numeric CSV column."""
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.mean(values) if values else float("nan")


def stdev_numeric(rows: list[dict], key: str) -> float:
    """Calculate sample standard deviation for a numeric CSV column."""
    values = [float(row[key]) for row in rows if row[key] != ""]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def make_environment(
    warehouse: Warehouse,
    seed: int,
    missing_probability: float,
) -> SimulationEnvironment:
    """Create a reproducible environment for one seed."""
    return SimulationEnvironment(
        warehouse=warehouse,
        seed=seed,
        missing_probability=missing_probability,
        model=HMMModel(),
        cell_to_segment=CELL_TO_SEGMENT,
    )


def warm_up(environment: SimulationEnvironment) -> None:
    """Collect observations before planning."""
    for _ in range(OBSERVATION_STEPS):
        environment.step()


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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for risk_weight in RISK_WEIGHTS:
        for missing_probability in MISSING_PROBABILITIES:
            rows = []

            for seed in SEEDS:
                # Each planner gets an independent replay of the same seeded scenario.
                # Identical warm-up and step order keep hidden-state sequences aligned.
                for planner_name in (
                    "standard_astar",
                    "fixed_risk_astar",
                    "hmm_risk_astar",
                ):
                    environment = make_environment(
                        warehouse,
                        seed,
                        missing_probability,
                    )
                    warm_up(environment)

                    if planner_name == "standard_astar":
                        risk_at = lambda position: 0.0

                        def planner():
                            return astar(warehouse, START, GOAL)

                    elif planner_name == "fixed_risk_astar":
                        risk_at = fixed_risks.__getitem__

                        def planner(risk_fn=risk_at, weight=risk_weight):
                            return risk_aware_astar(
                                warehouse,
                                START,
                                GOAL,
                                risk_at=risk_fn,
                                risk_weight=weight,
                            )

                    else:
                        risk_at = environment.risk_map.risk

                        def planner(risk_fn=risk_at, weight=risk_weight):
                            return risk_aware_astar(
                                warehouse,
                                START,
                                GOAL,
                                risk_at=risk_fn,
                                risk_weight=weight,
                            )

                    started = time.perf_counter()
                    path = planner()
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
                    predicted_risk = path_risk(path, risk_at)
                    congested_destinations = 0

                    # Advance the whole warehouse one step per robot move.
                    # Count the destination's hidden state at each arrival.
                    for destination in path[1:]:
                        environment.step()
                        hidden_state = environment.last_hidden_states[destination]
                        if hidden_state != "FREE":
                            congested_destinations += 1

                    congestion_rate = (
                        congested_destinations / moves if moves else 0.0
                    )

                    rows.append({
                        "seed": seed,
                        "planner": planner_name,
                        "found": True,
                        "moves": moves,
                        "predicted_cumulative_risk": f"{predicted_risk:.6f}",
                        "actual_congested_destinations": congested_destinations,
                        "actual_congestion_rate": f"{congestion_rate:.6f}",
                        "risk_aware_objective": (
                            f"{moves + risk_weight * predicted_risk:.6f}"
                        ),
                        "planning_time_ms": f"{planning_time_ms:.6f}",
                    })

            # Save one CSV and one summary after all seeds and planners
            # have been recorded for this missing-observation scenario.
            scenario_tag = f"weight_{risk_weight:.1f}_missing_{missing_probability:.1f}"
            csv_path = OUTPUT_DIR / f"{scenario_tag}_results.csv"
            columns = list(rows[0].keys())

            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

            summary_lines = [
                f"D6 ROBUSTNESS — MISSING OBSERVATION PROBABILITY {missing_probability:.1f}",
                f"Seeds: {list(SEEDS)}",
                f"Observation warm-up steps: {OBSERVATION_STEPS}",
                f"Missing observation probability: {missing_probability}",
                f"Risk weight: {risk_weight}",
                f"Start: {START}; Goal: {GOAL}",
                "Each move advances every traversable cell by one simulation step.",
                "Each planner replays the same seeded scenario independently.",
                "",
                "Planner summary",
                (
                    "planner,success_rate,mean_moves,sd_moves,"
                    "mean_congested_destinations,mean_congestion_rate,"
                    "mean_predicted_risk,mean_planning_time_ms"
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

                summary_lines.append(
                    f"{name},{success_rate:.3f},"
                    f"{mean_numeric(subset, 'moves'):.3f},"
                    f"{stdev_numeric(subset, 'moves'):.3f},"
                    f"{mean_numeric(subset, 'actual_congested_destinations'):.3f},"
                    f"{mean_numeric(subset, 'actual_congestion_rate'):.6f},"
                    f"{mean_numeric(subset, 'predicted_cumulative_risk'):.6f},"
                    f"{mean_numeric(subset, 'planning_time_ms'):.6f}"
                )

            summary_lines.extend([
                "",
                "LIMITATIONS",
                "This is a synthetic simulation, not real warehouse validation.",
                "The fixed-risk map is illustrative and independent of hidden states.",
                "Congestion is measured at arrival after advancing the whole grid.",
                "The planners use a static risk snapshot for the entire planned path.",
                "This experiment does not model robot-robot conflicts or travel delays.",
                "Planning-time measurements may be noisy.",
            ])

            summary_path = OUTPUT_DIR / f"{scenario_tag}_summary.txt"
            summary_path.write_text(
                "\n".join(summary_lines) + "\\n",
                encoding="utf-8",
            )

            print("\n".join(summary_lines))
            print(f"\nDetailed CSV: {csv_path}")
            print(f"Summary report: {summary_path}")


if __name__ == "__main__":
    main()
