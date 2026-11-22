"""Step 7: live M1 + M2 + M3 comparison on both proposal maps."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from statistics import mean, pstdev

from mapf_warehouse.assignment import (
    AssignAction,
    RiskAwareGreedy,
    TaskAssignmentEnvironment,
)
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map, load_scenarios
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.probabilistic.io import load_hmm_model
from mapf_warehouse.simulation.environment import SimulationEnvironment

DATA_DIR = Path("data/movingai")
MAPPING_DIR = Path("results/m3_d5_proposal_maps/segment_mappings")
LEARNED_MODEL_PATH = Path("results/hmm_segment_learning_m1_c3/learned_model.json")
MAPS = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
)
EVAL_SEEDS = (7_300, 7_301)
FLEET_SIZE = 4
ARRIVAL_RATE = 0.3
ARRIVAL_HORIZON = 10
CANDIDATE_COUNT = 3
MISSING_PROBABILITY = 0.1
CONGESTION_DELAY_PROBABILITY = 0.2
RISK_WEIGHT = 5.0
PLANNING_RISK_WEIGHT = 0.3
ROLLING_WINDOW = 8
MAX_STEPS = 500
OUTPUT_DIR = Path("results/end_to_end_step7")


def load_segment_mapping(map_name: str) -> dict[tuple[int, int], str]:
    path = MAPPING_DIR / f"segment_mapping_{map_name}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            (int(row["row"]), int(row["col"])): row["segment_id"]
            for row in csv.DictReader(stream)
        }


def select_starts(map_name: str) -> dict[str, tuple[int, int]]:
    scenarios = load_scenarios(DATA_DIR / f"{map_name}-random-1.scen")
    starts: dict[str, tuple[int, int]] = {}
    used = set()
    for row in scenarios:
        position = row["start"]
        if position not in used:
            used.add(position)
            starts[f"robot-{len(starts)}"] = position
        if len(starts) == FLEET_SIZE:
            break
    if len(starts) != FLEET_SIZE:
        raise ValueError(f"scenario file has fewer than {FLEET_SIZE} unique starts")
    return starts


def run_episode(map_name: str, seed: int, condition: str,
                learned_model: HMMModel) -> dict:
    warehouse = load_map(DATA_DIR / f"{map_name}.map")
    mapping = load_segment_mapping(map_name)
    validate_aisle_segments(warehouse, mapping)
    representative_by_segment: dict[str, tuple[int, int]] = {}
    for position, segment in mapping.items():
        representative_by_segment.setdefault(segment, position)

    starts = select_starts(map_name)
    simulation = SimulationEnvironment(
        warehouse,
        seed=seed,
        missing_probability=MISSING_PROBABILITY,
        model=HMMModel(),
        risk_model=learned_model,
        cell_to_segment=mapping,
    )
    if condition == "no_risk":
        policy_risk = lambda _position: 0.0
        planner_risk = lambda _position: 0.0
    elif condition == "hmm_risk":
        policy_risk = simulation.risk_map.risk
        planner_risk = simulation.risk_map.risk
    elif condition == "oracle_planner":
        # Operational policy features remain HMM-based; true state is passed
        # only to the route-cost callback for the oracle reference.
        policy_risk = simulation.risk_map.risk
        planner_risk = lambda position: float(
            simulation.hidden_state_at(position) != "FREE"
        )
    else:
        raise ValueError(f"unknown risk condition {condition!r}")

    environment = TaskAssignmentEnvironment(
        warehouse,
        starts,
        arrival_rate=ARRIVAL_RATE,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
        risk_at=policy_risk,
        planning_risk_at=planner_risk,
        rolling_planner="whca_star",
        rolling_window=ROLLING_WINDOW,
        planning_risk_weight=PLANNING_RISK_WEIGHT,
        planning_risk_wait_penalty=1.0 + PLANNING_RISK_WEIGHT,
        congestion_delay_probability=CONGESTION_DELAY_PROBABILITY,
        simulation=simulation,
    )
    environment.reset(seed=seed)
    policy = RiskAwareGreedy(RISK_WEIGHT)
    total_reward = sojourn = assignment_delay_total = planning_time = 0.0
    steps = generated = assigned = completed = planning_failures = 0
    assignment_delay_count = movement_delays = blocked_attempts = conflict_attempts = 0
    eligible_segments = sensor_reports = 0
    start_time = time.perf_counter()

    while not environment.done and steps < MAX_STEPS:
        context = environment.decision_context()
        if hasattr(context.observation, "hidden_states"):
            raise RuntimeError("hidden congestion state leaked into policy observation")
        oldest_arrival = (
            context.observation.pending_tasks[0].arrival_tick
            if context.observation.pending_tasks else None
        )
        action = policy.select_action(context, explore=False)
        assigned_task_id = (
            context.observation.pending_tasks[0].task_id
            if context.observation.pending_tasks
            and isinstance(action, AssignAction)
            else None
        )
        transition = environment.step(action)
        steps += 1
        positions = [robot.position for robot in transition.observation.robots]
        if len(positions) != len(set(positions)):
            raise RuntimeError("simulator produced a robot position conflict")
        total_reward += transition.reward
        generated += len(transition.info["arrived_task_ids"])
        assigned += transition.info["assigned_task_id"] is not None
        completed += len(transition.info["completed_task_ids"])
        sojourn += float(transition.info["sojourn_time"])
        if transition.info["assigned_task_id"] is not None:
            if assigned_task_id is None or oldest_arrival is None:
                raise RuntimeError("assignment delay could not be measured")
            assignment_delay_total += max(0, context.observation.tick - oldest_arrival)
            assignment_delay_count += 1
        planning_failures += int(transition.info["planning_failed"])
        planning_time += float(transition.info["planning_time_seconds"])
        movement_delays += int(transition.info["movement_delays"])
        blocked_attempts += int(transition.info["blocked_move_attempts"])
        conflict_attempts += int(transition.info["execution_conflicts"])
        eligible_segments += sum(
            reporter is not None for reporter in simulation.last_reporters.values()
        )
        sensor_reports += sum(
            reporter is not None
            and simulation.last_observations[representative_by_segment[segment]] is not None
            for segment, reporter in simulation.last_reporters.items()
        )

    wall_time = time.perf_counter() - start_time
    final = environment.observation()
    remaining = len(final.pending_tasks) + sum(not robot.idle for robot in final.robots)
    return {
        "map": map_name,
        "condition": condition,
        "policy": "risk_aware_greedy",
        "seed": seed,
        "fleet_size": FLEET_SIZE,
        "arrival_rate": ARRIVAL_RATE,
        "arrival_horizon": ARRIVAL_HORIZON,
        "candidate_count": CANDIDATE_COUNT,
        "missing_probability": MISSING_PROBABILITY,
        "congestion_delay_probability": CONGESTION_DELAY_PROBABILITY,
        "rolling_window": ROLLING_WINDOW,
        "steps": steps,
        "total_reward": round(total_reward, 5),
        "tasks_generated": generated,
        "tasks_assigned": assigned,
        "tasks_completed": completed,
        "tasks_remaining": remaining,
        "throughput_per_tick": round(completed / steps, 8) if steps else 0.0,
        "total_sojourn_time": round(sojourn, 5),
        "mean_service_time": round(sojourn / completed, 5) if completed else None,
        "mean_assignment_delay": round(assignment_delay_total / assignment_delay_count, 5)
        if assignment_delay_count else None,
        "planning_failures": planning_failures,
        "planning_time_seconds": round(planning_time, 6),
        "movement_delays": movement_delays,
        "blocked_move_attempts": blocked_attempts,
        "resolved_conflict_attempts": conflict_attempts,
        "eligible_segment_ticks": eligible_segments,
        "sensor_reports": sensor_reports,
        "report_rate_when_eligible": round(sensor_reports / eligible_segments, 6)
        if eligible_segments else None,
        "episode_wall_seconds": round(wall_time, 6),
        "truncated": not environment.done,
        "hit_step_cap": steps >= MAX_STEPS and not environment.done,
        "position_invariant_violations": 0,
        "hidden_state_policy_input": False,
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["map"], row["condition"]), []).append(row)
    summaries = []
    for (map_name, condition), group in sorted(groups.items()):
        output = {"map": map_name, "condition": condition, "seed_count": len(group)}
        for metric in (
            "steps", "total_reward", "tasks_generated", "tasks_assigned",
            "tasks_completed", "tasks_remaining", "throughput_per_tick",
            "mean_service_time", "mean_assignment_delay", "planning_failures",
            "planning_time_seconds", "movement_delays", "blocked_move_attempts",
            "resolved_conflict_attempts", "eligible_segment_ticks", "sensor_reports",
            "report_rate_when_eligible", "episode_wall_seconds",
        ):
            values = [row[metric] for row in group if row[metric] is not None]
            output[f"mean_{metric}"] = round(mean(values), 6) if values else None
            output[f"sd_{metric}"] = round(pstdev(values), 6) if len(values) > 1 else 0.0
        output["cap_hits"] = sum(row["hit_step_cap"] for row in group)
        output["position_invariant_violations"] = sum(
            row["position_invariant_violations"] for row in group
        )
        summaries.append(output)
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    learned_model = load_hmm_model(LEARNED_MODEL_PATH)
    rows = []
    for map_name in MAPS:
        for condition in ("no_risk", "hmm_risk", "oracle_planner"):
            for seed in EVAL_SEEDS:
                print(f"map={map_name} condition={condition} seed={seed}", flush=True)
                rows.append(run_episode(map_name, seed, condition, learned_model))
    summaries = summarize(rows)
    write_csv(OUTPUT_DIR / "per_episode.csv", rows)
    write_csv(OUTPUT_DIR / "summary.csv", summaries)
    configuration = {
        "maps": MAPS,
        "seeds": EVAL_SEEDS,
        "fleet_size": FLEET_SIZE,
        "arrival_rate": ARRIVAL_RATE,
        "arrival_horizon": ARRIVAL_HORIZON,
        "candidate_count": CANDIDATE_COUNT,
        "missing_probability": MISSING_PROBABILITY,
        "congestion_delay_probability": CONGESTION_DELAY_PROBABILITY,
        "planner": "rolling_whca_star",
        "rolling_window": ROLLING_WINDOW,
        "assignment_policy": "RiskAwareGreedy(risk_weight=5.0)",
        "planner_risk_weight": PLANNING_RISK_WEIGHT,
        "planner_wait_penalty": 1.0 + PLANNING_RISK_WEIGHT,
        "max_steps": MAX_STEPS,
        "learned_model": str(LEARNED_MODEL_PATH),
        "map_sources": [str(DATA_DIR / f"{name}.map") for name in MAPS],
        "segment_mappings": [
            str(MAPPING_DIR / f"segment_mapping_{name}.csv") for name in MAPS
        ],
        "oracle_visibility": "planner callback only; policy sees HMM risk",
        "run_count": len(rows),
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(rows)} end-to-end runs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
