"""M2 Step 6: evaluate assignment policies in the shared simulator.

The experiment uses the generated 6x6 map to keep the end-to-end grid
tractable. Hidden congestion and sparse reports evolve during execution. The
three conditions turn policy/planner risk inputs off, use the live HMM estimate,
or expose true state to the planner only for the oracle reference.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from mapf_warehouse.assignment import (
    AssignAction,
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
)
from mapf_warehouse.models import Warehouse
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.probabilistic.io import load_hmm_model
from mapf_warehouse.simulation.environment import SimulationEnvironment

WAREHOUSE = Warehouse(
    rows=6,
    cols=6,
    obstacles={(2, 2), (2, 3), (3, 2), (3, 3)},
)
STARTS = {
    "robot-0": (0, 0),
    "robot-1": (5, 5),
    "robot-2": (0, 5),
    "robot-3": (5, 0),
}
CONFIGS = (
    {"name": "baseline", "arrival_rate": 0.5, "fleet_size": 4,
     "candidate_count": 2, "delay_probability": 0.2,
     "missing_probability": 0.1},
    {"name": "load_high", "arrival_rate": 0.8, "fleet_size": 4,
     "candidate_count": 2, "delay_probability": 0.2,
     "missing_probability": 0.1},
    {"name": "fleet_small", "arrival_rate": 0.5, "fleet_size": 2,
     "candidate_count": 2, "delay_probability": 0.2,
     "missing_probability": 0.1},
    {"name": "candidates_high", "arrival_rate": 0.5, "fleet_size": 4,
     "candidate_count": 4, "delay_probability": 0.2,
     "missing_probability": 0.1},
    {"name": "delay_high", "arrival_rate": 0.5, "fleet_size": 4,
     "candidate_count": 2, "delay_probability": 0.4,
     "missing_probability": 0.1},
    {"name": "missing_high", "arrival_rate": 0.5, "fleet_size": 4,
     "candidate_count": 2, "delay_probability": 0.2,
     "missing_probability": 0.3},
    {"name": "combined_stress", "arrival_rate": 0.8, "fleet_size": 4,
     "candidate_count": 4, "delay_probability": 0.4,
     "missing_probability": 0.3},
)
ARRIVAL_HORIZON = 20
TRAIN_EPISODES = 25
TRAIN_STEP_CAP = 150
EVAL_SEEDS = (6_200, 6_201)
EVAL_STEP_CAP = 250
RISK_WEIGHT = 5.0
PLANNING_RISK_WEIGHT = 0.3
ROLLING_WINDOW = 5
MODEL_PATH = Path("results/hmm_segment_learning_m1_c3/learned_model.json")
DQN_CHECKPOINT = Path(
    "results/assignment_experiments/m2_d4_multiseed_reward_fix/dqn_seed101.npz"
)
DOUBLE_DQN_CHECKPOINT = Path(
    "results/assignment_experiments/m2_d4_multiseed_reward_fix/"
    "double_dqn_seed101.npz"
)
OUTPUT_DIR = Path("results/assignment_experiments/m2_step6_shared_simulation")


def segment_mapping() -> dict[tuple[int, int], str]:
    """Create compact row/aisle HMM segments over every valid map cell."""
    return {
        (row, col): f"row-{row}-aisle-{col // 3}"
        for row in range(WAREHOUSE.rows)
        for col in range(WAREHOUSE.cols)
        if WAREHOUSE.is_valid((row, col))
    }


def make_simulation(seed: int, missing_probability: float,
                    learned_model: HMMModel) -> SimulationEnvironment:
    return SimulationEnvironment(
        WAREHOUSE,
        seed=seed,
        missing_probability=missing_probability,
        model=HMMModel(),
        risk_model=learned_model,
        cell_to_segment=segment_mapping(),
    )


def make_environment(config: dict, seed: int, condition: str,
                     learned_model: HMMModel) -> TaskAssignmentEnvironment:
    starts = dict(list(STARTS.items())[:config["fleet_size"]])
    simulation = make_simulation(seed, config["missing_probability"], learned_model)
    if condition == "no_risk":
        policy_risk = lambda _position: 0.0
        planner_risk = lambda _position: 0.0
    elif condition == "hmm_risk":
        policy_risk = simulation.risk_map.risk
        planner_risk = simulation.risk_map.risk
    elif condition == "oracle_planner":
        # Policies still see the estimated RiskMap; true state reaches only
        # the routing cost callback, for the oracle comparison.
        policy_risk = simulation.risk_map.risk
        planner_risk = lambda position: float(
            simulation.hidden_state_at(position) != "FREE"
        )
    else:
        raise ValueError(f"unknown risk condition: {condition}")
    return TaskAssignmentEnvironment(
        WAREHOUSE,
        starts,
        arrival_rate=config["arrival_rate"],
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=config["candidate_count"],
        seed=seed,
        risk_at=policy_risk,
        planning_risk_at=planner_risk,
        rolling_planner="whca_star",
        rolling_window=ROLLING_WINDOW,
        planning_risk_weight=PLANNING_RISK_WEIGHT,
        planning_risk_wait_penalty=1.0 + PLANNING_RISK_WEIGHT,
        congestion_delay_probability=config["delay_probability"],
        simulation=simulation,
    )


def train_tabular(config: dict, learned_model: HMMModel) -> tuple[TabularQLearning, list[float]]:
    agent = TabularQLearning(seed=7_310 + config["fleet_size"])
    environment = make_environment(config, 7_000, "hmm_risk", learned_model)
    rewards = []
    for episode in range(TRAIN_EPISODES):
        rewards.append(agent.train_episode(
            environment,
            seed=7_500 + episode + config["fleet_size"] * 1_000,
            max_steps=TRAIN_STEP_CAP,
        ))
    return agent, rewards


def evaluate(agent, name: str, config: dict, condition: str, seed: int,
             learned_model: HMMModel) -> dict:
    environment = make_environment(config, seed, condition, learned_model)
    environment.reset(seed=seed)
    start = time.perf_counter()
    total_reward = 0.0
    tasks_assigned = tasks_completed = 0
    total_sojourn = assignment_delay_total = 0.0
    assignment_delay_count = planning_failures = movement_delays = 0
    blocked_attempts = execution_conflicts = 0
    planning_time = policy_time = 0.0
    steps = 0

    while not environment.done and steps < EVAL_STEP_CAP:
        policy_started = time.perf_counter()
        context = environment.decision_context()
        action = agent.select_action(context, explore=False)
        policy_time += time.perf_counter() - policy_started
        # Assignment actions name a robot; the assigned task is the oldest
        # queued task, captured from the same policy-visible observation.
        task_id = (
            context.observation.pending_tasks[0].task_id
            if isinstance(action, AssignAction) and context.observation.pending_tasks
            else None
        )
        arrival_by_id = {
            task.task_id: task.arrival_tick
            for task in context.observation.pending_tasks
        }
        step = environment.step(action)
        steps += 1
        positions = [robot.position for robot in step.observation.robots]
        if len(positions) != len(set(positions)):
            raise RuntimeError("shared execution produced a robot position conflict")
        total_reward += step.reward
        tasks_assigned += step.info["assigned_task_id"] is not None
        tasks_completed += len(step.info["completed_task_ids"])
        total_sojourn += float(step.info["sojourn_time"])
        assignment_delay = (
            arrival_by_id.get(task_id)
            if step.info["assigned_task_id"] is not None else None
        )
        if assignment_delay is not None:
            assignment_delay_total += max(0, context.observation.tick - assignment_delay)
            assignment_delay_count += 1
        planning_failures += int(step.info["planning_failed"])
        movement_delays += int(step.info["movement_delays"])
        blocked_attempts += int(step.info["blocked_move_attempts"])
        execution_conflicts += int(step.info["execution_conflicts"])
        planning_time += float(step.info["planning_time_seconds"])

    elapsed = time.perf_counter() - start
    final = environment.observation()
    remaining = len(final.pending_tasks) + sum(not robot.idle for robot in final.robots)
    return {
        "config": config["name"],
        "condition": condition,
        "policy": name,
        "seed": seed,
        "steps": steps,
        "total_reward": round(total_reward, 5),
        "tasks_assigned": tasks_assigned,
        "tasks_completed": tasks_completed,
        "tasks_remaining": remaining,
        "throughput_per_tick": round(tasks_completed / steps, 7) if steps else 0.0,
        "total_sojourn_time": round(total_sojourn, 5),
        "mean_service_time": round(total_sojourn / tasks_completed, 5)
        if tasks_completed else None,
        "mean_assignment_delay": round(assignment_delay_total / assignment_delay_count, 5)
        if assignment_delay_count else None,
        "planning_failures": planning_failures,
        "planning_time_seconds": round(planning_time, 6),
        "policy_time_seconds": round(policy_time, 6),
        "episode_wall_seconds": round(elapsed, 6),
        "movement_delays": movement_delays,
        "blocked_move_attempts": blocked_attempts,
        "execution_conflicts": execution_conflicts,
        "position_invariant_violations": 0,
        "truncated": not environment.done,
        "hit_step_cap": steps >= EVAL_STEP_CAP and not environment.done,
        "hidden_state_policy_input": False,
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["config"], row["condition"], row["policy"])].append(row)
    result = []
    for (config, condition, policy), group in sorted(groups.items()):
        row = {"config": config, "condition": condition, "policy": policy,
               "seed_count": len(group)}
        for metric in ("total_reward", "steps", "tasks_assigned", "tasks_completed",
                       "tasks_remaining", "throughput_per_tick",
                       "mean_service_time", "mean_assignment_delay",
                       "planning_failures", "planning_time_seconds",
                       "movement_delays", "blocked_move_attempts",
                       "execution_conflicts", "episode_wall_seconds"):
            values = [g[metric] for g in group if g[metric] is not None]
            row[f"mean_{metric}"] = round(mean(values), 6) if values else None
            row[f"sd_{metric}"] = round(pstdev(values), 6) if len(values) > 1 else 0.0
        row["cap_hits"] = sum(g["hit_step_cap"] for g in group)
        row["planning_failure_runs"] = sum(g["planning_failures"] > 0 for g in group)
        result.append(row)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    learned_model = load_hmm_model(MODEL_PATH)
    dqn = DQNAgent(hidden_size=32, batch_size=16, replay_capacity=4_000,
                   target_update_frequency=50, epsilon_start=1.0,
                   epsilon_end=0.05, epsilon_decay_steps=2_000,
                   discount=0.99, seed=102)
    dqn.load(DQN_CHECKPOINT)
    double_dqn = DoubleDQNAgent(hidden_size=32, batch_size=16,
                                replay_capacity=4_000,
                                target_update_frequency=50,
                                epsilon_start=1.0, epsilon_end=0.05,
                                epsilon_decay_steps=2_000,
                                discount=0.99, seed=103)
    double_dqn.load(DOUBLE_DQN_CHECKPOINT)
    all_rows = []
    training_rows = []

    for config in CONFIGS:
        print(f"training/evaluating profile={config['name']}", flush=True)
        tabular, rewards = train_tabular(config, learned_model)
        training_rows.extend({"config": config["name"], "episode": i + 1,
                              "reward": reward}
                             for i, reward in enumerate(rewards))
        policies = {
            "nearest_greedy": NearestRobotGreedy(),
            "risk_aware_greedy": RiskAwareGreedy(RISK_WEIGHT),
            "tabular_q": tabular,
            "dqn_seed101": dqn,
            "double_dqn_seed101": double_dqn,
        }
        for condition in ("no_risk", "hmm_risk", "oracle_planner"):
            for policy_name, agent in policies.items():
                for seed in EVAL_SEEDS:
                    all_rows.append(evaluate(
                        agent, policy_name, config, condition, seed, learned_model
                    ))

    summaries = summarize(all_rows)
    write_csv(OUTPUT_DIR / "per_episode.csv", all_rows)
    write_csv(OUTPUT_DIR / "tabular_training.csv", training_rows)
    write_csv(OUTPUT_DIR / "summary.csv", summaries)
    config = {
        "map": "generated_6x6_with_four_center_obstacles",
        "configs": CONFIGS,
        "arrival_horizon": ARRIVAL_HORIZON,
        "train_episodes_per_config": TRAIN_EPISODES,
        "train_step_cap": TRAIN_STEP_CAP,
        "evaluation_seeds": EVAL_SEEDS,
        "evaluation_step_cap": EVAL_STEP_CAP,
        "rolling_planner": "whca_star",
        "rolling_window": ROLLING_WINDOW,
        "risk_weight_assignment": RISK_WEIGHT,
        "risk_weight_planning": PLANNING_RISK_WEIGHT,
        "learned_hmm_model": str(MODEL_PATH),
        "dqn_checkpoint": str(DQN_CHECKPOINT),
        "double_dqn_checkpoint": str(DOUBLE_DQN_CHECKPOINT),
        "oracle_visibility": "true hidden state is used only by planner callback",
        "run_count": len(all_rows),
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(all_rows)} evaluations to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
