"""Run a proposal-map smoke acceptance of RiskMap-to-rolling-ECBS wiring."""

from __future__ import annotations

import argparse
import csv
import time
from itertools import pairwise
from pathlib import Path

from benchmark_m3_d5_segment_risk import read_mapping
from benchmark_m3_proposal_maps import case_instances

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.integration import plan_rolling_window_with_risk_map
from mapf_warehouse.probabilistic import HMMModel, load_hmm_model
from mapf_warehouse.simulation import SimulationEnvironment

MAP_NAMES = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
)


def validate_window(plan, warehouse, agents, window_size: int, commit_steps: int) -> str | None:
    if plan is None:
        return "rolling planner returned no window"
    if set(plan.window_paths) != {agent.agent_id for agent in agents}:
        return "window returned a different agent set"
    for agent in agents:
        path = plan.window_paths[agent.agent_id]
        if len(path) != window_size + 1 or path[0] != agent.start:
            return f"invalid window shape or start for {agent.agent_id}"
        if any(not warehouse.is_valid(position) for position in path):
            return f"invalid cell in window for {agent.agent_id}"
        if any(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) not in (0, 1)
            for a, b in pairwise(path)
        ):
            return f"illegal step in window for {agent.agent_id}"
        committed = plan.committed_paths[agent.agent_id]
        if committed != path[:commit_steps + 1]:
            return f"invalid committed prefix for {agent.agent_id}"
    if detect_conflicts(plan.window_paths):
        return "window contains a vertex or edge-swap conflict"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/movingai"))
    parser.add_argument(
        "--mapping-dir", type=Path,
        default=Path("results/m3_d5_proposal_maps/segment_mappings"),
    )
    parser.add_argument(
        "--model", type=Path,
        default=Path("results/hmm_segment_learning_m1_c3/learned_model.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/m3_d6_integration/rolling_riskmap_acceptance.csv"),
    )
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--commit-steps", type=int, default=4)
    parser.add_argument("--risk-weight", type=float, default=5.0)
    parser.add_argument("--ecbs-max-high-level-nodes", type=int, default=25)
    args = parser.parse_args()
    if args.agents < 1 or args.warmup_steps < 1:
        parser.error("agents and warm-up steps must be positive")
    if args.window_size < 1 or not 1 <= args.commit_steps <= args.window_size:
        parser.error("require 1 <= commit-steps <= window-size")

    estimator_model = load_hmm_model(args.model)
    records: list[dict[str, object]] = []
    for map_index, map_name in enumerate(MAP_NAMES):
        map_path = args.data_dir / f"{map_name}.map"
        scenario_path = args.data_dir / f"{map_name}-random-1.scen"
        mapping_path = args.mapping_dir / f"segment_mapping_{map_name}.csv"
        warehouse = load_map(map_path)
        mapping = read_mapping(mapping_path)
        validate_aisle_segments(warehouse, mapping)
        agents = case_instances(warehouse, scenario_path, args.agents, 1)[0]

        for condition, risk_weight in (("no_risk", 0.0), ("segment_hmm", args.risk_weight)):
            seed = 93001 + map_index
            environment = SimulationEnvironment(
                warehouse,
                seed=seed,
                missing_probability=args.missing_probability,
                model=HMMModel(),
                risk_model=estimator_model,
                cell_to_segment=mapping,
            )
            for _ in range(args.warmup_steps):
                snapshot = environment.step()
            if set(snapshot) != set(mapping):
                raise ValueError(f"RiskMap snapshot does not cover {map_name}")

            started = time.perf_counter()
            error = ""
            plan = None
            try:
                plan = plan_rolling_window_with_risk_map(
                    warehouse,
                    agents,
                    environment.risk_map,
                    window_size=args.window_size,
                    commit_steps=args.commit_steps,
                    planner="ecbs",
                    ecbs_max_high_level_nodes=args.ecbs_max_high_level_nodes,
                    risk_weight=risk_weight,
                )
            except Exception as exc:  # noqa: BLE001 - record acceptance outcome.
                error = f"{type(exc).__name__}: {exc}"
            runtime = time.perf_counter() - started
            validation = validate_window(
                plan, warehouse, agents, args.window_size, args.commit_steps
            )
            success = validation is None
            records.append({
                "map": map_name,
                "scenario_file": scenario_path.name,
                "agents": len(agents),
                "condition": condition,
                "seed": seed,
                "warmup_steps": args.warmup_steps,
                "missing_probability": args.missing_probability,
                "window_size": args.window_size,
                "commit_steps": args.commit_steps,
                "planner": "ECBS",
                "risk_weight": risk_weight,
                "risk_cells": len(snapshot),
                "segments": len(set(mapping.values())),
                "success": int(success),
                "runtime_s": runtime,
                "failure_reason": "" if success else (error or validation or "unknown"),
            })
            print(
                f"{map_name} {condition}: {'PASS' if success else 'FAIL'} "
                f"({runtime:.3f}s; {len(snapshot)} risk cells)"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"CSV: {args.output.resolve()}")
    if not all(int(row["success"]) for row in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
