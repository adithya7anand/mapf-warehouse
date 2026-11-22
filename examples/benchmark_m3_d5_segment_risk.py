"""Compare no-risk, segment-HMM-risk, and oracle-risk routing on proposal maps."""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

from benchmark_m3_proposal_maps import case_instances, run_rolling, validate_paths

from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.models import Position, Warehouse
from mapf_warehouse.probabilistic import HMMModel, load_hmm_model
from mapf_warehouse.simulation import SimulationEnvironment

MAP_NAMES = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
)
DEFAULT_MODEL_PATH = Path("results/hmm_segment_learning_m1_c3/learned_model.json")
DEFAULT_MAPPING_DIR = Path("results/m3_d5_proposal_maps/segment_mappings")
DEFAULT_OUTPUT_DIR = Path("results/m3_d5_proposal_maps/segment_risk_c2")
PLANNERS = ("ECBS full-trip", "rolling WHCA*", "rolling ECBS")


def read_mapping(path: Path) -> dict[Position, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        mapping = {
            (int(row["row"]), int(row["col"])): row["segment_id"]
            for row in csv.DictReader(handle)
        }
    return mapping


def generate_risk_fields(
    map_path: Path,
    mapping_path: Path,
    *,
    seed: int,
    warmup_steps: int,
    missing_probability: float,
    estimator_model: HMMModel,
) -> tuple[dict[Position, float], dict[Position, float], dict[Position, float], int]:
    warehouse = load_map(map_path)
    mapping = read_mapping(mapping_path)
    validate_aisle_segments(warehouse, mapping)
    environment = SimulationEnvironment(
        warehouse,
        seed=seed,
        missing_probability=missing_probability,
        model=HMMModel(),
        risk_model=estimator_model,
        cell_to_segment=mapping,
    )
    for _ in range(warmup_steps):
        hmm_risk = environment.step()
    if set(hmm_risk) != set(mapping):
        raise ValueError("HMM risk snapshot does not cover all mapped cells")

    hidden = environment.last_hidden_states
    state_names = set(estimator_model.hidden_states)
    if set(hidden) != set(mapping) or not set(hidden.values()) <= state_names:
        raise ValueError("Oracle state snapshot does not match mapped cells/states")
    oracle_risk = {
        position: float(state != "FREE") for position, state in hidden.items()
    }
    zero_risk = {position: 0.0 for position in mapping}
    if any(not 0.0 <= risk <= 1.0 for risk in hmm_risk.values()):
        raise ValueError("HMM risk snapshot contains a non-probability")

    segment_count = len(set(mapping.values()))
    return hmm_risk, oracle_risk, zero_risk, segment_count


def risk_exposure(
    paths: dict[str, list[Position]],
    field: dict[Position, float],
) -> float:
    """Sum entered-cell risk across all agents; waits incur risk too."""
    return sum(
        field[position]
        for path in paths.values()
        for position in path[1:]
    )


def run_one(
    planner_name: str,
    run,
    warehouse: Warehouse,
    agents,
    *,
    metadata: dict[str, Any],
    planned_risk: dict[Position, float],
    oracle_risk: dict[Position, float],
) -> dict[str, Any]:
    started = time.perf_counter()
    error = ""
    try:
        paths = run()
    except Exception as exc:  # noqa: BLE001 - failures are benchmark results.
        paths = None
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - started
    validation = validate_paths(paths, warehouse, agents)
    success = validation is None
    arrivals: dict[str, int] = {}
    if success and paths is not None:
        arrivals = {
            agent.agent_id: next(
                step for step, cell in enumerate(paths[agent.agent_id])
                if cell == agent.goal
            )
            for agent in agents
        }
    return {
        **metadata,
        "planner": planner_name,
        "success": int(success),
        "runtime_s": runtime,
        "sum_of_costs": sum(arrivals.values()) if success else None,
        "makespan": max(arrivals.values()) if success else None,
        "physical_moves": (
            sum(
                start != end
                for path in paths.values()
                for start, end in pairwise(path)
            ) if success and paths is not None else None
        ),
        "planned_risk_exposure": (
            risk_exposure(paths, planned_risk) if success and paths is not None else None
        ),
        "oracle_risk_exposure": (
            risk_exposure(paths, oracle_risk) if success and paths is not None else None
        ),
        "failure_reason": "" if success else (error or validation or "unknown"),
    }


def save_risk_fields(
    output_dir: Path,
    map_name: str,
    mapping: dict[Position, str],
    hmm_risk: dict[Position, float],
    oracle_risk: dict[Position, float],
    zero_risk: dict[Position, float],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for label, field in (
        ("no_risk", zero_risk),
        ("segment_hmm", hmm_risk),
        ("oracle", oracle_risk),
    ):
        output_path = output_dir / f"{label}_{map_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("row", "col", "segment_id", "timestep", "risk"))
            for position in sorted(mapping):
                writer.writerow((position[0], position[1], mapping[position], 1,
                                 f"{field[position]:.8f}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/movingai"))
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--scenario-sets", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--instances-per-set", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument("--risk-weight", type=float, default=5.0)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--commit-steps", type=int, default=4)
    parser.add_argument("--ecbs-weight", type=float, default=1.2)
    parser.add_argument("--max-high-level-nodes", type=int, default=25)
    args = parser.parse_args()
    if args.agents < 1 or args.instances_per_set < 1 or args.warmup_steps < 1:
        parser.error("agents, instances, and warm-up steps must be positive")
    if args.window_size < 1 or not 1 <= args.commit_steps <= args.window_size:
        parser.error("require 1 <= commit-steps <= window-size")
    if args.risk_weight <= 0 or args.ecbs_weight < 1 or args.max_high_level_nodes < 1:
        parser.error("risk weight must be positive, ECBS weight >=1, node cap positive")
    if not 0.0 <= args.missing_probability <= 1.0:
        parser.error("missing probability must be between 0 and 1")
    if any(not 1 <= value <= 25 for value in args.scenario_sets):
        parser.error("scenario sets must be between 1 and 25")

    estimator_model = load_hmm_model(args.model)
    rows: list[dict[str, Any]] = []
    for map_index, map_name in enumerate(MAP_NAMES):
        map_path = args.data_dir / f"{map_name}.map"
        mapping_path = args.mapping_dir / f"segment_mapping_{map_name}.csv"
        warehouse = load_map(map_path)
        mapping = read_mapping(mapping_path)
        seed = 91001 + map_index
        hmm_risk, oracle_risk, zero_risk, segment_count = generate_risk_fields(
            map_path,
            mapping_path,
            seed=seed,
            warmup_steps=args.warmup_steps,
            missing_probability=args.missing_probability,
            estimator_model=estimator_model,
        )
        save_risk_fields(
            args.output_dir, map_name, mapping, hmm_risk, oracle_risk, zero_risk
        )
        print(
            f"{map_name}: seed={seed}, {segment_count} segments, "
            f"{args.warmup_steps} warm-up steps, {len(hmm_risk)} cell risks"
        )
        for scenario_set in args.scenario_sets:
            scenario_path = args.data_dir / f"{map_name}-random-{scenario_set}.scen"
            instances = case_instances(
                warehouse,
                scenario_path,
                args.agents,
                args.instances_per_set,
            )
            for instance, agents in enumerate(instances):
                for condition, planned_risk, beta in (
                    ("no_risk", zero_risk, 0.0),
                    ("segment_hmm", hmm_risk, args.risk_weight),
                    ("oracle", oracle_risk, args.risk_weight),
                ):
                    metadata = {
                        "map": map_name,
                        "scenario_set": scenario_set,
                        "scenario_file": scenario_path.name,
                        "instance": instance,
                        "agents": len(agents),
                        "condition": condition,
                        "seed": seed,
                        "warmup_steps": args.warmup_steps,
                        "missing_probability": args.missing_probability,
                        "risk_weight": beta,
                        "window_size": args.window_size,
                        "commit_steps": args.commit_steps,
                        "ecbs_weight": args.ecbs_weight,
                    }
                    risk_at = lambda position, timestep, field=planned_risk: field.get(position, 0.0)
                    common = {
                        "warehouse": warehouse,
                        "agents": agents,
                        "metadata": metadata,
                        "planned_risk": planned_risk,
                        "oracle_risk": oracle_risk,
                    }
                    rows.append(run_one(
                        PLANNERS[0],
                        partial(
                            ecbs,
                            warehouse,
                            agents,
                            weight=args.ecbs_weight,
                            max_high_level_nodes=args.max_high_level_nodes,
                            risk_at=risk_at if beta else None,
                            risk_weight=beta,
                        ),
                        **common,
                    ))
                    for planner in ("whca_star", "ecbs"):
                        rows.append(run_one(
                            "rolling " + planner,
                            partial(
                                run_rolling,
                                warehouse,
                                agents,
                                planner=planner,
                                window_size=args.window_size,
                                commit_steps=args.commit_steps,
                                ecbs_weight=args.ecbs_weight,
                                ecbs_max_high_level_nodes=args.max_high_level_nodes,
                                risk_weight=beta,
                                risk_field={(position, 1): value for position, value in planned_risk.items()},
                            ),
                            **common,
                        ))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "matched_segment_risk_routing.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = args.output_dir / "matched_segment_risk_summary.txt"
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["condition"], row["planner"]), []).append(row)
    lines = [
        "M3-D5-C2 matched segment-risk routing comparison",
        f"Rows: {len(rows)}; scenario instances: {len(rows) // (len(PLANNERS) * 3)}",
        f"Model: {args.model}; generator model: default HMM; warm-up: {args.warmup_steps}; missing probability: {args.missing_probability}",
        f"Risk weight: {args.risk_weight}; rolling window/commit: {args.window_size}/{args.commit_steps}; ECBS weight: {args.ecbs_weight}",
        "Risk is a one-step posterior/oracle snapshot held static during each route. Simulator emits one reading per segment per warm-up step; robot proximity is not modeled.",
        "",
    ]
    for (condition, planner), group in groups.items():
        successful = [row for row in group if row["success"]]
        mean_soc = statistics.mean(row["sum_of_costs"] for row in successful) if successful else float("nan")
        mean_true_risk = statistics.mean(row["oracle_risk_exposure"] for row in successful) if successful else float("nan")
        lines.append(
            f"{condition} | {planner}: success {len(successful)}/{len(group)}, "
            f"median runtime {statistics.median(row['runtime_s'] for row in group):.4f}s, "
            f"mean SOC {mean_soc:.2f}, mean oracle-risk exposure {mean_true_risk:.2f}"
        )
    lines.extend(("", f"CSV: {output_path}", "Risk snapshots: one CSV per map and condition."))
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CSV: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()


