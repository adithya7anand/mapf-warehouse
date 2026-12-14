"""One evaluation loop, fixed measurement denominators and auditable traces."""

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np

from mapf_warehouse.assignment import (
    BusyRobotWaitRule,
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    PriorOnlyPolicy,
    ResidualDQNAgent,
    ResidualEvolutionStrategy,
    ResidualTabularQ,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
)
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map, load_scenarios
from mapf_warehouse.experiments.config import (
    RICH_CONTEXT_POLICIES,
    ROOT,
    V2_LEARNERS,
    EpisodeConfig,
)
from mapf_warehouse.experiments.decisions import DecisionRecorder
from mapf_warehouse.models import Warehouse
from mapf_warehouse.probabilistic.io import load_hmm_model
from mapf_warehouse.probabilistic.metrics import multiclass_log_loss
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline
from mapf_warehouse.simulation.environment import SimulationEnvironment


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_environment(config: EpisodeConfig, root: Path = ROOT):
    if config.map_name == "small":
        warehouse = Warehouse(6, 6, {(2, 2), (2, 3), (3, 2), (3, 3)})
        cells = [(r, c) for r in range(6) for c in range(6) if warehouse.is_valid((r, c))]
        mapping = {p: f"row-{p[0]}-aisle-{p[1] // 3}" for p in cells}
        corners = [(0, 0), (5, 5), (0, 5), (5, 0)]
        starts = corners + [p for p in cells if p not in corners]
    else:
        warehouse = load_map(root / "data/movingai" / f"{config.map_name}.map")
        path = (root / "results/m3_d5_proposal_maps/segment_mappings"
                / f"segment_mapping_{config.map_name}.csv")
        with path.open(newline="") as stream:
            mapping = {(int(r["row"]), int(r["col"])): r["segment_id"]
                       for r in csv.DictReader(stream)}
        validate_aisle_segments(warehouse, mapping)
        scenarios = load_scenarios(root / "data/movingai"
                                   / f"{config.map_name}-random-{config.scenario}.scen")
        starts = list(dict.fromkeys(r["start"] for r in scenarios
                                   if warehouse.is_valid(r["start"])))
    if config.fleet_size > len(starts):
        raise ValueError("not enough unique valid robot starts")
    robots = {f"robot-{i}": p for i, p in enumerate(starts[:config.fleet_size])}
    hidden_model = config.hidden_model()
    risk_model = (load_hmm_model(root / config.risk_model_path)
                  if config.risk_model_path else hidden_model)
    simulation = SimulationEnvironment(
        warehouse, seed=config.seed, missing_probability=config.missing_probability,
        model=hidden_model, risk_model=risk_model, cell_to_segment=mapping,
    )

    def oracle(position):
        # At tick zero no hidden state has been generated: expose only the prior.
        if simulation.step_number == 0:
            return 1.0 - hidden_model.initial[hidden_model.hidden_states.index("FREE")]
        return float(simulation.hidden_state_at(position) != "FREE")

    policy_risk = planner_risk = simulation.risk_map.risk
    if config.condition == "no_risk":
        policy_risk = planner_risk = lambda _position: 0.0
    elif config.condition == "hmm_assignment":
        planner_risk = lambda _position: 0.0
    elif config.condition == "hmm_planner":
        policy_risk = lambda _position: 0.0
    elif config.condition == "oracle_planner":
        planner_risk = oracle
    elif config.condition == "oracle_system":
        policy_risk = planner_risk = oracle
    environment = TaskAssignmentEnvironment(
        warehouse, robots, arrival_rate=config.arrival_rate,
        arrival_horizon=config.arrival_horizon, candidate_count=config.candidate_count,
        seed=config.seed, risk_at=policy_risk, planning_risk_at=planner_risk,
        rolling_planner=config.planner, rolling_window=config.window_size,
        rolling_commit_steps=config.commit_steps, ecbs_weight=config.ecbs_weight,
        ecbs_max_high_level_nodes=config.ecbs_max_high_level_nodes,
        planning_timeout_seconds=config.planning_timeout_seconds,
        planning_risk_weight=config.risk_weight,
        planning_risk_wait_penalty=config.risk_wait_penalty,
        congestion_delay_probability=config.delay_probability,
        stall_threshold=config.stall_threshold, simulation=simulation,
        rich_context=config.policy in RICH_CONTEXT_POLICIES,
    )
    representatives = {}
    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            p = (row, col)
            if warehouse.is_valid(p):
                representatives.setdefault(mapping.get(p, p), p)
    return environment, simulation, representatives


def build_policy(config: EpisodeConfig, root: Path = ROOT):
    if config.policy == "nearest":
        return NearestRobotGreedy()
    if config.policy == "risk_aware":
        return RiskAwareGreedy(config.policy_risk_weight)
    if config.policy == "prior_only":
        return PriorOnlyPolicy(config.policy_risk_weight)
    if config.policy == "busy_robot_wait":
        return BusyRobotWaitRule(config.policy_risk_weight)
    if config.policy in V2_LEARNERS:
        if config.policy == "tabular_v2":
            payload = json.loads((root / config.policy_checkpoint).read_text())
            policy = ResidualTabularQ.from_checkpoint_payload(payload, seed=config.policy_seed)
        elif config.policy == "es_v2":
            policy = ResidualEvolutionStrategy.from_checkpoint(root / config.policy_checkpoint,
                                                               seed=config.policy_seed)
        else:
            policy = ResidualDQNAgent.from_checkpoint(root / config.policy_checkpoint,
                                                      seed=config.policy_seed)
            if policy.double_dqn != (config.policy == "double_dqn_v2"):
                raise ValueError("checkpoint DQN variant does not match the configured policy")
        if policy.risk_weight != config.policy_risk_weight:
            raise ValueError("checkpoint prior risk weight differs from policy_risk_weight")
        return policy
    if config.policy == "tabular":
        policy = TabularQLearning(seed=config.policy_seed)
        payload = json.loads((root / config.policy_checkpoint).read_text())
        for row in payload["q_values"]:
            policy.q_values[(tuple(row["state"]), tuple(row["action"]))] = float(row["value"])
        return policy
    cls = DoubleDQNAgent if config.policy == "double_dqn" else DQNAgent
    policy = cls(seed=config.policy_seed, hidden_size=config.policy_hidden_size)
    policy.load(root / config.policy_checkpoint)
    return policy


def summarize_episode(config: EpisodeConfig, ticks: list[dict], tasks: list[dict],
                      status: str, wall_seconds: float, error: str | None = None) -> dict:
    """Measurement is (warmup, warmup+measurement]; drain is reported separately."""
    measured = [t for t in ticks if config.warmup_steps < t["tick"] <= config.arrival_horizon]
    full = len(measured) == config.measurement_steps
    final_tick = ticks[-1]["tick"] if ticks else 0
    completed = [t for t in tasks if t["completed_tick"] is not None]
    measured_completions = [t for t in completed
                           if config.warmup_steps < t["completed_tick"] <= config.arrival_horizon]
    cohort = [t for t in tasks if config.warmup_steps < t["arrival_tick"] <= config.arrival_horizon]
    services = [t["completed_tick"] - t["arrival_tick"] for t in measured_completions]
    fields = ("planning_time_seconds", "planner_called", "planning_failed", "movement_delays",
              "blocked_move_attempts", "execution_conflicts", "committed_vertex_collisions",
              "committed_edge_swap_collisions", "stall_event", "stalled_robot_count")
    total = {f"measurement_{field}": sum(t[field] for t in measured) for field in fields}
    segment_ticks = sum(t["segments"] for t in measured)
    eligible = sum(t["eligible_segments"] for t in measured)
    reports = sum(t["sensor_reports"] for t in measured)
    scored = sum(t["scored_segments"] for t in measured)
    return {
        "status": status, "error": error, "steps": final_tick,
        "measurement_complete": full, "observed_measurement_steps": len(measured),
        "tasks_generated": len(tasks), "tasks_completed": len(completed),
        "tasks_remaining": len(tasks) - len(completed),
        "measurement_arrivals": len(cohort), "measurement_completions": len(measured_completions),
        "measurement_backlog": measured[-1]["unfinished_count"] if measured else None,
        "measurement_backlog_growth": len(cohort) - len(measured_completions),
        "measurement_backlog_growth_per_tick": (len(cohort) - len(measured_completions))
        / config.measurement_steps if full else None,
        "measurement_backlog_area": sum(-t["reward"] for t in measured),
        "throughput_per_tick": len(measured_completions) / config.measurement_steps if full else None,
        "observed_throughput_per_tick": len(measured_completions) / len(measured) if measured else None,
        "cohort_completion_fraction": sum(t["completed_tick"] is not None
                                           and t["completed_tick"] <= config.arrival_horizon
                                           for t in cohort) / len(cohort) if cohort else None,
        "mean_service_time_completed": float(np.mean(services)) if services else None,
        "p95_service_time_completed": float(np.quantile(services, 0.95)) if services else None,
        "service_time_sample_size": len(services),
        "mean_planning_seconds_per_step": total["measurement_planning_time_seconds"] / len(measured)
        if measured else None,
        "total_reward": sum(t["reward"] for t in ticks),
        "eligible_segment_ticks": eligible, "segment_ticks": segment_ticks,
        "sensor_reports": reports,
        "eligibility_rate": eligible / segment_ticks if segment_ticks else None,
        "report_rate_when_eligible": reports / eligible if eligible else None,
        "estimator_accuracy": sum(t["correct_segments"] for t in measured) / scored if scored else None,
        "estimator_log_loss": sum(t["log_loss_sum"] for t in measured) / scored if scored else None,
        "estimator_brier_score": sum(t["brier_sum"] for t in measured) / scored if scored else None,
        "episode_stall_events": sum(t["stall_event"] for t in ticks),
        "episode_stalled_robot_steps": sum(t["stalled_robot_count"] for t in ticks),
        "max_no_progress_streak": max((t["max_no_progress_streak"] for t in ticks), default=0),
        "stall_threshold": config.stall_threshold,
        "hit_step_cap": status == "step_cap", "hit_drain_cap": status == "drain_cap",
        "timed_out": status in ("episode_timeout", "planning_timeout", "budget_timeout"),
        "episode_wall_seconds": wall_seconds,
        "oracle_assignment_input": config.condition == "oracle_system",
        "oracle_planning_input": config.condition in ("oracle_system", "oracle_planner"),
        **total,
    }


def run_episode(config: EpisodeConfig, *, root: Path = ROOT,
                on_tick: Callable[[dict], None] | None = None,
                decisions: bool = False) -> dict:
    """Evaluate a frozen policy; no learning, replay or exploration occurs here.

    Returns metrics and per-tick/task records. Wall-clock limits interrupt Python
    search on macOS/Linux; timeouts keep only fully observed transitions.

    ``decisions`` also counts every decision (:class:`DecisionRecorder`) and
    returns the counts under ``"decisions"``. It turns on the rich decision
    context for every policy: the extras read static distances only and change
    no decision (drop-14 replayed all 330 frozen E5 cases exactly with them on).
    """
    started = perf_counter()
    ticks, task_rows = [], {}
    status, error = "horizon_reached", None
    recorder = None
    try:
        with deadline(config.episode_timeout_seconds, "episode_timeout"):
            environment, simulation, representatives = build_environment(config, root)
            policy = build_policy(config, root)
            if decisions:
                environment.rich_context = True
                recorder = DecisionRecorder(config, policy, len(environment.robot_starts))
            end = config.arrival_horizon + config.drain_steps
            for _ in range(min(end, config.max_steps)):
                context = environment.decision_context()
                action = policy.select_action(context, explore=False)
                if recorder is not None:
                    recorder.observe(context, action)
                transition = environment.step(action)
                if recorder is not None:
                    recorder.after_step(transition)
                tick, info = transition.observation.tick, transition.info
                arrivals = []
                for task in transition.observation.pending_tasks:
                    if task.task_id not in task_rows:
                        task_rows[task.task_id] = {
                            "task_id": task.task_id, "arrival_tick": task.arrival_tick,
                            "pickup": task.pickup, "delivery": task.delivery,
                            "assigned_tick": None, "completed_tick": None,
                        }
                        arrivals.append(task_rows[task.task_id].copy())
                if info["assigned_task_id"] is not None:
                    task_rows[info["assigned_task_id"]]["assigned_tick"] = context.observation.tick
                for task_id in info["completed_task_ids"]:
                    task_rows[task_id]["completed_tick"] = tick
                hidden = [simulation.hidden_state_at(p) for p in representatives.values()]
                reports = sum(simulation.last_reporters[key] is not None
                              and simulation.last_observations[p] is not None
                              for key, p in representatives.items())
                correct = scored = 0
                log_loss = brier = 0.0
                if config.score_estimator:
                    for p, actual in zip(representatives.values(), hidden, strict=True):
                        probabilities = simulation.risk_map.probabilities_at(p)
                        correct += max(probabilities, key=probabilities.get) == actual
                        scored += 1
                        log_loss += multiclass_log_loss(probabilities, actual)
                        brier += sum((value - (label == actual))**2
                                     for label, value in probabilities.items())
                record = {
                    "tick": tick, "reward": transition.reward, **info,
                    "segments": len(representatives),
                    "eligible_segments": sum(v is not None for v in simulation.last_reporters.values()),
                    "sensor_reports": reports, "scored_segments": scored,
                    "correct_segments": correct, "log_loss_sum": log_loss, "brier_sum": brier,
                    "hidden_state_sha256": _hash(hidden), "arrival_sha256": _hash(arrivals),
                    "arrivals": arrivals,
                }
                ticks.append(record)
                if on_tick:
                    on_tick(record)
                if transition.done:
                    status = "complete"
                    break
            else:
                if config.max_steps < end:
                    status = "step_cap"
                elif config.drain_steps:
                    status = "drain_cap"
    except DeadlineExceeded as exc:
        status, error = exc.kind, str(exc)
    tasks = list(task_rows.values())
    metrics = summarize_episode(config, ticks, tasks, status, perf_counter() - started, error)
    # Compact evidence survives archiving the large per-tick logs. Compare only
    # complete equal-horizon episodes, including warm-up.
    metrics.update({
        "arrival_trace_sha256": _hash([t["arrival_sha256"] for t in ticks]),
        "hidden_trace_sha256": _hash([t["hidden_state_sha256"] for t in ticks]),
    })
    result = {
        "config": config.to_dict(), "streams": config.streams(),
        "metrics": metrics,
        "ticks": ticks, "tasks": tasks,
    }
    if decisions:
        if recorder is None:
            recorder = DecisionRecorder(config, None, config.fleet_size)
        result["decisions"] = recorder.row()
    return result
