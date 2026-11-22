
"""Compare dynamic replanning with standard and fixed-risk A*."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from statistics import mean

from evaluate_hmm_planning_benefit_v3 import (
    COLS,
    GOAL,
    HIGH_RISK_CELLS,
    OBSERVATION_STEPS,
    OBSTACLES,
    ROWS,
    SEEDS,
    START,
    build_risk_map,
    generate_timeline,
)

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Position, Warehouse

OUTPUT_DIR = Path("results/hmm_planning_benefit_v5")
RISK_WEIGHT = 1.0
MAX_MOVES = 4 * ROWS * COLS

PLANNERS = (
    "standard_astar",
    "fixed_risk_astar",
    "hmm_risk_astar",
)


def run_episode(
    planner_name: str,
    warehouse: Warehouse,
    valid_cells: list[Position],
    observations: list[dict[Position, str | None]],
    hidden_states: list[dict[Position, str]],
    fixed_risks: dict[Position, float],
) -> dict[str, object]:
    """Run one planner using a private belief map and shared timeline."""

    risk_map = build_risk_map(
        warehouse,
        valid_cells,
        observations,
    )

    position = START
    moves = 0
    congested_moves = 0
    cumulative_predicted_risk = 0.0
    total_planning_time_ms = 0.0
    failed = False

    while position != GOAL and moves < MAX_MOVES:
        timeline_index = OBSERVATION_STEPS + moves

        # All planners receive the same current observation batch.
        # Only the HMM planner uses these updates for route costs.
        for cell in valid_cells:
            risk_map.update(
                cell,
                observations[timeline_index][cell],
            )

        started = time.perf_counter()

        if planner_name == "standard_astar":
            risk_at = lambda cell: 0.0
            path = astar(warehouse, position, GOAL)

        elif planner_name == "fixed_risk_astar":
            risk_at = fixed_risks.__getitem__
            path = risk_aware_astar(
                warehouse,
                position,
                GOAL,
                risk_at=risk_at,
                risk_weight=RISK_WEIGHT,
            )

        else:
            risk_at = risk_map.risk
            path = risk_aware_astar(
                warehouse,
                position,
                GOAL,
                risk_at=risk_at,
                risk_weight=RISK_WEIGHT,
            )

        total_planning_time_ms += (
            time.perf_counter() - started
        ) * 1000

        if not path or len(path) < 2:
            failed = position != GOAL
            break

        # Execute only the first move, then replan next step.
        destination = path[1]
        cumulative_predicted_risk += risk_at(destination)

        if hidden_states[timeline_index][destination] != "FREE":
            congested_moves += 1

        position = destination
        moves += 1

    success = position == GOAL
    congestion_rate = (
        congested_moves / moves if moves else 0.0
    )

    return {
        "planner": planner_name,
        "success": success,
        "moves": moves,
        "congested_moves": congested_moves,
        "congestion_rate": congestion_rate,
        "predicted_cumulative_risk": cumulative_predicted_risk,
        "planning_time_ms": total_planning_time_ms,
        "replans": moves + (1 if success else 0),
        "failed": failed,
    }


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
        cell: 0.9 if cell in HIGH_RISK_CELLS else 0.05
        for cell in valid_cells
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []

    timeline_length = OBSERVATION_STEPS + MAX_MOVES

    for seed in SEEDS:
        observations, hidden_states = generate_timeline(
            warehouse,
            valid_cells,
            seed,
            timeline_length,
        )

        for planner_name in PLANNERS:
            result = run_episode(
                planner_name,
                warehouse,
                valid_cells,
                observations,
                hidden_states,
                fixed_risks,
            )
            result["seed"] = seed
            results.append(result)

    results_path = OUTPUT_DIR / "dynamic_replanning_results.csv"

    with results_path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    summary = [
        "HMM DYNAMIC REPLANNING V5",
        f"Seeds: {list(SEEDS)}",
        f"Risk weight: {RISK_WEIGHT}",
        f"Warm-up steps: {OBSERVATION_STEPS}",
        f"Maximum moves per episode: {MAX_MOVES}",
        f"Start: {START}; Goal: {GOAL}",
        "Each planner uses the same timeline per seed.",
        "Each planner has its own HMM belief map.",
        "Only the first step of each planned route is executed.",
        "",
        (
            "planner,success_rate,mean_moves,mean_congested_moves,"
            "mean_congestion_rate,mean_predicted_risk,"
            "mean_total_planning_time_ms"
        ),
    ]

    for planner_name in PLANNERS:
        subset = [
            row for row in results
            if row["planner"] == planner_name
        ]
        successful = [row for row in subset if row["success"]]

        summary.append(
            f"{planner_name},"
            f"{len(successful) / len(subset):.3f},"
            f"{mean([float(r['moves']) for r in subset]):.3f},"
            f"{mean([float(r['congested_moves']) for r in subset]):.3f},"
            f"{mean([float(r['congestion_rate']) for r in subset]):.6f},"
            f"{mean([float(r['predicted_cumulative_risk']) for r in subset]):.6f},"
            f"{mean([float(r['planning_time_ms']) for r in subset]):.6f}"
        )

    summary.extend([
        "",
        "LIMITATIONS",
        "Synthetic congestion model; not real warehouse validation.",
        "One robot and one start-goal task are evaluated.",
        "Risk is a soft route cost, not a hard obstacle constraint.",
        "All cells provide observations at each simulated time step.",
        "Planning time excludes observation generation and belief updates.",
        "The congestion metric counts non-FREE destination states.",
        "Results require further statistical analysis.",
    ])

    summary_path = OUTPUT_DIR / "dynamic_replanning_summary.txt"
    summary_path.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary))
    print(f"\nDetailed results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
