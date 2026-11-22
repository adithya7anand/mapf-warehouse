"""Evaluate routes planned from the learned M1-C3 HMM risk map."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.integration import RiskMap, plan_with_risk_map
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic import load_hmm_model
from mapf_warehouse.simulation import CongestionGenerator

DEFAULT_MODEL = Path("results/hmm_segment_learning_m1_c3/learned_model.json")
DEFAULT_OUTPUT = Path("results/m1_c4_learned_routing")
ROWS = 5
COLS = 8
ROUTE = ((0, 0), (4, 7))
RISK_WEIGHT = 5.0
WARMUP_STEPS = 100
SEEDS = range(20_001, 20_031)


def segment_layout() -> tuple[Warehouse, dict[Position, str]]:
    warehouse = Warehouse(ROWS, COLS, set())
    segments = {
        (row, col): f"aisle_{col}"
        for row in range(ROWS)
        for col in range(COLS)
    }
    return warehouse, segments


def route_congestion(
    path: list[Position], generator: CongestionGenerator
) -> int:
    return sum(generator.hidden_state_at(position) != "FREE" for position in path[1:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")

    model = load_hmm_model(args.model)
    warehouse, cell_to_segment = segment_layout()
    start, goal = ROUTE
    rows: list[dict[str, object]] = []

    for seed in range(SEEDS.start, SEEDS.start + args.seeds):
        generator = CongestionGenerator(
            model=model, seed=seed, missing_probability=0.1,
            cell_to_segment=cell_to_segment,
        )
        risk_map = RiskMap(warehouse, model=model, cell_to_segment=cell_to_segment)
        for _ in range(WARMUP_STEPS):
            for col in range(COLS):
                observation = generator.observe((0, col))
                risk_map.update((0, col), observation)

        standard_path = astar(warehouse, start, goal)
        learned_path = plan_with_risk_map(
            warehouse, start, goal, risk_map, risk_weight=RISK_WEIGHT
        )
        if standard_path is None or learned_path is None:
            raise RuntimeError(f"No route found for seed {seed}")

        rows.extend(
            [
                {
                    "seed": seed,
                    "planner": "standard_astar",
                    "path": json.dumps(standard_path),
                    "moves": len(standard_path) - 1,
                    "predicted_risk": "",
                    "congested_moves": route_congestion(standard_path, generator),
                },
                {
                    "seed": seed,
                    "planner": "learned_hmm_risk_astar",
                    "path": json.dumps(learned_path),
                    "moves": len(learned_path) - 1,
                    "predicted_risk": sum(risk_map.risk(pos) for pos in learned_path[1:]),
                    "congested_moves": route_congestion(learned_path, generator),
                },
            ]
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_file = args.output_dir / "routing_comparison.csv"
    with result_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Model: {args.model}")
    print(f"Paired routing runs: {args.seeds}")
    print(f"Results: {result_file}")


if __name__ == "__main__":
    main()
