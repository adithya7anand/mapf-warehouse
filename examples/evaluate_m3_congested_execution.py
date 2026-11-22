"""Execute matched proposal-map routes under hidden congestion and blockage."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from benchmark_m3_d5_segment_risk import read_mapping
from benchmark_m3_proposal_maps import case_instances

from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.models import Agent
from mapf_warehouse.probabilistic import HMMModel, load_hmm_model
from mapf_warehouse.simulation import SimulationEnvironment
from mapf_warehouse.simulation.random_seeds import derive_seed

ROOT = Path(__file__).resolve().parents[1]
MAP_NAMES = ("warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2")
DEFAULT_MODEL = ROOT / "results" / "hmm_segment_learning_m1_c3" / "learned_model.json"


def resolve_moves(proposed, origins):
    """Enforce vertex and swap safety with deterministic loser-stays rules."""
    targets = dict(proposed)
    conflicts = 0
    ids = sorted(targets)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            if (
                targets[first] == origins[second]
                and targets[second] == origins[first]
                and origins[first] != origins[second]
            ):
                targets[first] = origins[first]
                targets[second] = origins[second]
                conflicts += 1
    entrants = defaultdict(list)
    for robot_id, target in targets.items():
        if target != origins[robot_id]:
            entrants[target].append(robot_id)
    for robot_ids in entrants.values():
        for robot_id in sorted(robot_ids)[1:]:
            targets[robot_id] = origins[robot_id]
            conflicts += 1
    changed = True
    while changed:
        changed = False
        staying = {origins[rid] for rid, target in targets.items() if target == origins[rid]}
        for robot_id in ids:
            if targets[robot_id] != origins[robot_id] and targets[robot_id] in staying:
                targets[robot_id] = origins[robot_id]
                conflicts += 1
                changed = True
    if len(set(targets.values())) != len(targets):
        raise RuntimeError("movement resolver produced a vertex conflict")
    return targets, conflicts


def simulate_case(
    warehouse, mapping, model, agents, *, seed, planner, risk_weight,
    window_size, delay_probability, missing_probability, max_steps,
    ecbs_max_high_level_nodes,
):
    simulation = SimulationEnvironment(
        warehouse, seed=seed, missing_probability=missing_probability,
        model=HMMModel(), risk_model=model, cell_to_segment=mapping,
    )
    positions = {agent.agent_id: agent.start for agent in agents}
    goals = {agent.agent_id: agent.goal for agent in agents}
    segment_representatives = {}
    for cell, segment in mapping.items():
        segment_representatives.setdefault(segment, cell)
    arrivals = {robot_id: None for robot_id in positions}
    move_rng = random.Random(derive_seed(seed, "movement"))
    totals = {
        "planning_failures": 0,
        "movement_delays": 0,
        "blocked_attempts": 0,
        "execution_conflicts": 0,
        "eligible_segment_ticks": 0,
        "reports_received": 0,
        "position_invariant_violations": 0,
        "move_attempts": 0,
        "physical_moves": 0,
        "max_no_motion_streak": 0,
    }
    no_motion = 0
    started = time.perf_counter()

    for tick in range(1, max_steps + 1):
        simulation.step(positions)
        totals["eligible_segment_ticks"] += sum(
            reporter is not None for reporter in simulation.last_reporters.values()
        )
        totals["reports_received"] += sum(
            simulation.last_observations[representative] is not None
            for representative in segment_representatives.values()
        )

        active = [
            Agent(robot_id, position, goals[robot_id])
            for robot_id, position in positions.items()
        ]
        if planner == "prioritized_ca_star":
            planned = prioritized_planning(warehouse, active)
            if planned is None:
                totals["planning_failures"] += 1
                proposed = dict(positions)
            else:
                proposed = {
                    robot_id: path[min(1, len(path) - 1)]
                    for robot_id, path in planned.items()
                }
        else:
            plan = plan_whca_window(
                warehouse,
                active,
                window_size=window_size,
                commit_steps=1,
                priority_start=tick - 1,
                planner="whca_star" if planner == "rolling_whca_star" else "ecbs",
                ecbs_weight=1.2,
                ecbs_max_high_level_nodes=ecbs_max_high_level_nodes,
                risk_at=(lambda pos, _time: simulation.risk_map.risk(pos))
                if risk_weight > 0 else None,
                risk_weight=risk_weight,
            )
            if plan is None:
                totals["planning_failures"] += 1
                proposed = dict(positions)
            else:
                proposed = {robot_id: path[-1] for robot_id, path in plan.committed_paths.items()}

        origins = dict(positions)
        targets = dict(proposed)
        for robot_id, target in proposed.items():
            origin = origins[robot_id]
            if target == origin:
                continue
            totals["move_attempts"] += 1
            state = simulation.hidden_state_at(target)
            if state == "BLOCKED":
                targets[robot_id] = origin
                totals["blocked_attempts"] += 1
            elif state == "CONGESTED" and move_rng.random() < delay_probability:
                targets[robot_id] = origin
                totals["movement_delays"] += 1

        positions, conflicts = resolve_moves(targets, origins)
        totals["execution_conflicts"] += conflicts
        totals["physical_moves"] += sum(positions[key] != origins[key] for key in positions)
        if len(set(positions.values())) != len(positions):
            totals["position_invariant_violations"] += 1
        for robot_id, position in positions.items():
            if position == goals[robot_id] and arrivals[robot_id] is None:
                arrivals[robot_id] = tick
        if positions == origins and any(value is None for value in arrivals.values()):
            no_motion += 1
            totals["max_no_motion_streak"] = max(totals["max_no_motion_streak"], no_motion)
        else:
            no_motion = 0
        if all(value is not None for value in arrivals.values()):
            break

    runtime = time.perf_counter() - started
    completed = sum(value is not None for value in arrivals.values())
    total_ticks = tick
    totals.update({
        "steps": total_ticks,
        "agents": len(agents),
        "agents_completed": completed,
        "success": int(completed == len(agents)),
        "capped": int(completed < len(agents) and total_ticks >= max_steps),
        "sum_of_costs": sum(value for value in arrivals.values() if value is not None),
        "makespan": max((value for value in arrivals.values() if value is not None), default=""),
        "mean_completion_tick": statistics.mean(value for value in arrivals.values() if value is not None) if completed else "",
        "wall_runtime_seconds": runtime,
        "report_rate": totals["reports_received"] / max(1, totals["eligible_segment_ticks"]),
        "eligible_segment_fraction": totals["eligible_segment_ticks"] / max(1, total_ticks * len(segment_representatives)),
        "report_fraction_of_all_segment_ticks": totals["reports_received"] / max(1, total_ticks * len(segment_representatives)),
    })
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "movingai")
    parser.add_argument("--mapping-dir", type=Path, default=ROOT / "results" / "m3_d5_proposal_maps" / "segment_mappings")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "m3_congested_execution")
    parser.add_argument("--scenario-sets", type=int, nargs="+", default=[1])
    parser.add_argument("--maps", type=str, nargs="+", choices=MAP_NAMES, default=list(MAP_NAMES))
    parser.add_argument("--skip-risk-weighted-ecbs", action="store_true")
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--delay-probability", type=float, default=0.2)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument("--risk-weights", type=float, nargs="+", default=[0.0, 5.0])
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--ecbs-max-high-level-nodes", type=int, default=25)
    args = parser.parse_args()
    if args.agents < 1 or args.max_steps < 1 or args.ecbs_max_high_level_nodes < 1:
        parser.error("agents, max steps and ECBS cap must be positive")
    if not 0 <= args.delay_probability <= 1 or not 0 <= args.missing_probability <= 1:
        parser.error("delay and missing probabilities must be in [0,1]")
    if any(value < 1 or value > 25 for value in args.scenario_sets):
        parser.error("scenario sets must be in 1..25")
    if any(weight < 0 for weight in args.risk_weights) or any(size < 1 for size in args.window_sizes):
        parser.error("risk weights must be non-negative and window sizes positive")

    model = load_hmm_model(args.model)
    rows = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_path = args.output_dir / "per_case.csv"
    fields = [
        "map", "scenario_set", "scenario_file", "seed", "planner", "risk_weight",
        "window_size", "delay_probability_q", "missing_probability_when_eligible",
        "ecbs_max_high_level_nodes", "planning_failures", "movement_delays",
        "blocked_attempts", "execution_conflicts", "eligible_segment_ticks",
        "reports_received", "position_invariant_violations", "move_attempts",
        "physical_moves", "max_no_motion_streak", "steps", "agents",
        "agents_completed", "success", "capped", "sum_of_costs", "makespan",
        "mean_completion_tick", "wall_runtime_seconds", "report_rate",
        "eligible_segment_fraction", "report_fraction_of_all_segment_ticks",
        "failure_reason",
    ]
    with case_path.open("w", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=fields).writeheader()
    for map_index, map_name in enumerate(args.maps):
        warehouse = load_map(args.data_dir / f"{map_name}.map")
        mapping = read_mapping(args.mapping_dir / f"segment_mapping_{map_name}.csv")
        validate_aisle_segments(warehouse, mapping)
        configurations = [("prioritized_ca_star", 0.0, 1)]
        configurations.extend(
            (planner, risk, window)
            for planner in ("rolling_whca_star", "rolling_ecbs")
            for risk in args.risk_weights
            for window in args.window_sizes
            if not (
                args.skip_risk_weighted_ecbs
                and planner == "rolling_ecbs"
                and risk > 0
            )
        )
        for scenario_set in args.scenario_sets:
            scenario_file = args.data_dir / f"{map_name}-random-{scenario_set}.scen"
            agents = case_instances(warehouse, scenario_file, args.agents, 1)[0]
            seed = 95001 + map_index * 100 + scenario_set
            for planner, risk_weight, window in configurations:
                try:
                    result = simulate_case(
                        warehouse, mapping, model, agents, seed=seed,
                        planner=planner, risk_weight=risk_weight,
                        window_size=window,
                        delay_probability=args.delay_probability,
                        missing_probability=args.missing_probability,
                        max_steps=args.max_steps,
                        ecbs_max_high_level_nodes=args.ecbs_max_high_level_nodes,
                    )
                    failure = ""
                except Exception as exc:  # noqa: BLE001 - preserve failures as benchmark rows.
                    result = {}
                    failure = f"{type(exc).__name__}: {exc}"
                row = {
                    "map": map_name,
                    "scenario_set": scenario_set,
                    "scenario_file": scenario_file.name,
                    "seed": seed,
                    "planner": planner,
                    "risk_weight": risk_weight,
                    "window_size": window,
                    "delay_probability_q": args.delay_probability,
                    "missing_probability_when_eligible": args.missing_probability,
                    "ecbs_max_high_level_nodes": args.ecbs_max_high_level_nodes,
                    **result,
                    "failure_reason": failure,
                }
                rows.append(row)
                with case_path.open("a", newline="", encoding="utf-8") as stream:
                    csv.DictWriter(stream, fieldnames=fields).writerow(row)
                print(
                    f"{map_name} scenario={scenario_set} {planner} "
                    f"beta={risk_weight:g} w={window}: "
                    f"{result.get('success', 'ERROR')} success "
                    f"{result.get('steps', 'ERROR')} ticks {failure}",
                    flush=True,
                )

    groups = defaultdict(list)
    for row in rows:
        if "success" in row:
            groups[(row["map"], row["planner"], row["risk_weight"], row["window_size"])].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        summaries.append({
            "map": key[0],
            "planner": key[1],
            "risk_weight": key[2],
            "window_size": key[3],
            "cases": len(group),
            "success_rate": statistics.mean(int(row["success"]) for row in group),
            "mean_steps": statistics.mean(int(row["steps"]) for row in group),
            "mean_delays": statistics.mean(int(row["movement_delays"]) for row in group),
            "mean_blocked_attempts": statistics.mean(int(row["blocked_attempts"]) for row in group),
            "mean_planning_failures": statistics.mean(int(row["planning_failures"]) for row in group),
            "mean_runtime_seconds": statistics.mean(float(row["wall_runtime_seconds"]) for row in group),
            "capped_cases": sum(int(row["capped"]) for row in group),
            "invariant_violations": sum(int(row["position_invariant_violations"]) for row in group),
        })
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (args.output_dir / "experiment_config.json").write_text(json.dumps({
        "maps": args.maps,
        "scenario_sets": args.scenario_sets,
        "agents": args.agents,
        "delay_probability_q": args.delay_probability,
        "missing_probability_when_eligible": args.missing_probability,
        "risk_weights": args.risk_weights,
        "window_sizes": args.window_sizes,
        "max_steps": args.max_steps,
        "ecbs_max_high_level_nodes": args.ecbs_max_high_level_nodes,
        "m1_model": str(args.model),
        "execution": "hidden BLOCKED target rejects entry; CONGESTED target delays with probability q; deterministic vertex/swap conflict resolution",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
