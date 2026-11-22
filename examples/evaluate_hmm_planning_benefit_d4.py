
"""Evaluate HMM-guided dynamic replanning across warehouse scenarios."""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from evaluate_hmm_planning_benefit_v3 import (
    COLS,
    MISSING_PROBABILITY,
    OBSERVATION_STEPS,
    ROWS,
    SEEDS,
    build_risk_map,
    generate_timeline,
)

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Position, Warehouse

OUTPUT_DIR = Path("results/hmm_planning_benefit_d4")
RISK_WEIGHTS = (1.0, 2.0, 5.0)
MAX_MOVES = 4 * ROWS * COLS

# Each layout uses the same grid dimensions but different obstacles.
LAYOUTS = {
    "layout_1": {
        "obstacles": {(1, 3), (2, 3), (3, 3), (5, 5), (4, 6)},
        "routes": [
            ((3, 0), (3, 8)),
            ((0, 0), (6, 8)),
        ],
    },
    "layout_2": {
        "obstacles": {
            (1, 2), (2, 2), (3, 2), (4, 2),
            (2, 5), (3, 5), (4, 5), (5, 5),
        },
        "routes": [
            ((3, 0), (3, 8)),
            ((0, 0), (6, 8)),
        ],
    },
    "layout_3": {
        "obstacles": {
            (1, 4), (2, 4), (4, 4), (5, 4),
            (3, 1), (3, 2), (3, 6), (3, 7),
        },
        "routes": [
            ((3, 0), (3, 8)),
            ((0, 0), (6, 8)),
        ],
    },
}


def make_fixed_risks(
    valid_cells: list[Position],
) -> dict[Position, float]:
    """Create an illustrative fixed risk map for the layout."""
    high_risk_cells = {
        cell
        for cell in valid_cells
        if cell[0] in (2, 3, 4) and cell[1] in (3, 4, 5)
    }
    return {
        cell: 0.9 if cell in high_risk_cells else 0.05
        for cell in valid_cells
    }

def make_oracle_risks(
    hidden_states: dict[Position, str],
) -> dict[Position, float]:
    """Return perfect-information risk values for the current time step."""
    return {
        position: 0.0 if state == "FREE" else 1.0
        for position, state in hidden_states.items()
    }


def run_episode(
    planner_name: str,
    risk_weight: float,
    warehouse: Warehouse,
    valid_cells: list[Position],
    start: Position,
    goal: Position,
    observations: list[dict[Position, str | None]],
    hidden_states: list[dict[Position, str]],
    fixed_risks: dict[Position, float],
    layout_name: str,
    route_name: str,
    seed: int,
) -> dict[str, object]:
    """Run a planner, executing one move before replanning."""
    risk_map = build_risk_map(warehouse, valid_cells, observations)

    position = start
    moves = 0
    congested_moves = 0
    predicted_risk = 0.0
    planning_time_ms = 0.0
    failed = False

    while position != goal and moves < MAX_MOVES:
        timeline_index = OBSERVATION_STEPS + moves

        # Every planner receives observations from the same timeline.
        # Each episode maintains its own belief map.
        for cell in valid_cells:
            risk_map.update(
                cell,
                observations[timeline_index][cell],
            )

        if planner_name == "standard_astar":
            risk_at = lambda cell: 0.0
        elif planner_name == "fixed_risk_astar":
            risk_at = fixed_risks.__getitem__
        elif planner_name == "oracle_risk_astar":
            oracle_risks = make_oracle_risks(
                hidden_states[timeline_index]
            )
            risk_at = oracle_risks.__getitem__
        else:
            risk_at = risk_map.risk

        started = time.perf_counter()

        if planner_name == "standard_astar":
            path = astar(warehouse, position, goal)
        else:
            path = risk_aware_astar(
                warehouse,
                position,
                goal,
                risk_at=risk_at,
                risk_weight=risk_weight,
            )

        planning_time_ms += (
            time.perf_counter() - started
        ) * 1000

        if not path or len(path) < 2:
            failed = position != goal
            break

        # Execute only the first move, then replan.
        destination = path[1]
        predicted_risk += risk_at(destination)

        if hidden_states[timeline_index][destination] != "FREE":
            congested_moves += 1

        position = destination
        moves += 1

    success = position == goal

    return {
        "layout": layout_name,
        "route": route_name,
        "seed": seed,
        "planner": planner_name,
        "risk_weight": risk_weight,
        "success": success,
        "moves": moves,
        "congested_moves": congested_moves,
        "congestion_rate": (
            congested_moves / moves if moves else 0.0
        ),
        "predicted_cumulative_risk": predicted_risk,
        "planning_time_ms": planning_time_ms,
        "failed": failed,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write dictionaries to CSV."""
    if not rows:
        raise ValueError(f"No results to write: {path}")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    timeline_length = OBSERVATION_STEPS + MAX_MOVES

    for layout_name, config in LAYOUTS.items():
        warehouse = Warehouse(
            rows=ROWS,
            cols=COLS,
            obstacles=set(config["obstacles"]),
        )

        valid_cells = [
            (row, col)
            for row in range(ROWS)
            for col in range(COLS)
            if warehouse.is_valid((row, col))
        ]

        fixed_risks = make_fixed_risks(valid_cells)

        for route_index, (start, goal) in enumerate(config["routes"], 1):
            route_name = f"route_{route_index}"

            if not warehouse.is_valid(start) or not warehouse.is_valid(goal):
                raise ValueError(
                    f"Invalid start or goal in {layout_name}, {route_name}"
                )

            for seed in SEEDS:
                observations, hidden_states = generate_timeline(
                    warehouse,
                    valid_cells,
                    seed,
                    timeline_length,
                )

                # Standard A* is independent of risk weight.
                planner_configs = [
                    ("standard_astar", 0.0),
                ]

                for weight in RISK_WEIGHTS:
                    planner_configs.append(("fixed_risk_astar", weight))
                    planner_configs.append(("hmm_risk_astar", weight))
                    planner_configs.append(("oracle_risk_astar", weight))

                for planner_name, weight in planner_configs:
                    result = run_episode(
                        planner_name=planner_name,
                        risk_weight=weight,
                        warehouse=warehouse,
                        valid_cells=valid_cells,
                        start=start,
                        goal=goal,
                        observations=observations,
                        hidden_states=hidden_states,
                        fixed_risks=fixed_risks,
                        layout_name=layout_name,
                        route_name=route_name,
                        seed=seed,
                    )
                    results.append(result)

    results_path = OUTPUT_DIR / "dynamic_replanning_results.csv"
    write_csv(results_path, results)

    # Pair each risk-aware result with standard A* on the same scenario and seed.
    standard_by_key = {
        (row["layout"], row["route"], row["seed"]): row
        for row in results
        if row["planner"] == "standard_astar"
    }

    paired_rows: list[dict[str, object]] = []

    for row in results:
        if row["planner"] not in (
                "hmm_risk_astar",
                "oracle_risk_astar",
        ):
            continue

        key = (row["layout"], row["route"], row["seed"])
        standard = standard_by_key[key]

        paired_rows.append({
            "layout": row["layout"],
            "route": row["route"],
            "seed": row["seed"],
            "planner": row["planner"],
            "risk_weight": row["risk_weight"],
            "standard_success": standard["success"],
            "candidate_success": row["success"],
            "standard_moves": standard["moves"],
            "candidate_moves": row["moves"],
            "standard_congested_moves": standard["congested_moves"],
            "candidate_congested_moves": row["congested_moves"],
            "standard_congestion_rate": standard["congestion_rate"],
            "candidate_congestion_rate": row["congestion_rate"],
            "rate_difference_candidate_minus_standard": (
                float(row["congestion_rate"])
                - float(standard["congestion_rate"])
            ),
            "planning_time_difference_ms": (
                float(row["planning_time_ms"])
                - float(standard["planning_time_ms"])
            ),
        })

    paired_path = OUTPUT_DIR / "paired_differences.csv"
    write_csv(paired_path, paired_rows)

    # Summarize each planner configuration across all scenarios and seeds.
    groups: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in results:
        groups[(str(row["planner"]), float(row["risk_weight"]))].append(row)

    summary_lines = [
        "D4: HMM-GUIDED DYNAMIC REPLANNING",
        f"Layouts: {len(LAYOUTS)}",
        "Routes per layout: 2",
        f"Seeds: {len(SEEDS)}",
        f"Warm-up observations: {OBSERVATION_STEPS}",
        f"Missing observation probability: {MISSING_PROBABILITY}",
        f"Risk weights: {RISK_WEIGHTS}",
        "Timelines are shared across planners for each layout and seed.",
        "Each episode has a private HMM belief map.",
        "Only the first move of each planned route is executed.",
        "Oracle reference uses true cell states at the current step, not future states.",
        "Oracle maps FREE to risk 0 and all non-FREE states to risk 1; these cells remain traversable.",
        "",
        (
            "planner,weight,episodes,success_rate,mean_moves,"
            "mean_congested_moves,mean_congestion_rate,"
            "mean_predicted_risk,mean_planning_time_ms"
        ),
    ]

    for (planner_name, weight), subset in sorted(groups.items()):
        summary_lines.append(
            f"{planner_name},{weight:.1f},{len(subset)},"
            f"{mean([float(r['success']) for r in subset]):.3f},"
            f"{mean([float(r['moves']) for r in subset]):.3f},"
            f"{mean([float(r['congested_moves']) for r in subset]):.3f},"
            f"{mean([float(r['congestion_rate']) for r in subset]):.6f},"
            f"{mean([float(r['predicted_cumulative_risk']) for r in subset]):.6f},"
            f"{mean([float(r['planning_time_ms']) for r in subset]):.6f}"
        )

    summary_lines.extend([
        "",
        "PAIRED RISK-AWARE PLANNERS MINUS STANDARD A*",
        "Negative candidate-minus-standard congestion-rate differences favor the candidate planner.",
        "",
        (
            "planner,weight,n,mean_rate_difference,sd_rate_difference,"
            "improved,tied,worsened,mean_planning_time_difference_ms"
        ),
    ])

    for planner_name in ("hmm_risk_astar", "oracle_risk_astar"):
        for weight in RISK_WEIGHTS:
            subset = [
                row for row in paired_rows
                if row["planner"] == planner_name
                   and float(row["risk_weight"]) == weight
            ]

            differences = [
                float(row["rate_difference_candidate_minus_standard"])
                for row in subset
            ]
            time_differences = [
                float(row["planning_time_difference_ms"])
                for row in subset
            ]

            summary_lines.append(
                f"{planner_name},{weight:.1f},{len(subset)},"
                f"{mean(differences):.6f},"
                f"{stdev(differences) if len(differences) > 1 else 0.0:.6f},"
                f"{sum(value < 0 for value in differences)},"
                f"{sum(value == 0 for value in differences)},"
                f"{sum(value > 0 for value in differences)},"
                f"{mean(time_differences):.6f}"
            )

    summary_lines.extend([
        "",
        "LIMITATIONS",
        "Synthetic congestion model; no real warehouse validation.",
        "Single robot; robot-robot conflicts are not modeled.",
        "All valid cells provide observations at each simulated step.",
        "Fixed risk regions are illustrative, not learned from ground truth.",
        "Planning time excludes observation generation and belief updates.",
        "Scenario-seed runs share the same timeline within each layout and seed.",
        "Aggregate results should also be inspected by layout and route.",
    ])

    summary_path = OUTPUT_DIR / "dynamic_replanning_summary.txt"
    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))
    print(f"\nDetailed results: {results_path}")
    print(f"Paired comparisons: {paired_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
