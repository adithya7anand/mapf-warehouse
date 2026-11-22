"""D5 — Proposal-map policy evaluation.

Evaluates all five policies (NearestGreedy, RiskAwareGreedy, TabularQ, DQN,
DoubleDQN) on the two MovingAI proposal maps under two load configurations
(light and heavy lambda) and two fleet sizes (k=4, k=8).

The DQN and DoubleDQN checkpoints are the D4 small-map-trained agents.
Training on proposal maps directly is infeasible within the project's compute
budget (~4.7s/episode × 200 episodes × 8 combinations = ~2 hours); the D4
checkpoint transfers the learned assignment heuristic to the new maps.
The TabularQ agent is retrained on each (map, config) combination because its
discretised state space generalises poorly across map sizes.

Outputs:
  results/assignment_experiments/m2_d5_proposal_maps/
    training_curves_{map_key}_{config}.csv    -- TabularQ per-episode reward
    policy_comparison_{map_key}_{config}.csv  -- per-seed metrics (all 5 policies)
    summary.json                              -- aggregate results and config
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from mapf_warehouse.assignment import (
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
    evaluate_policy_episode,
)
from mapf_warehouse.benchmarks.movingai import load_map, load_scenarios

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/movingai")
MAP_CONFIGS = [
    ("warehouse_a", "warehouse-10-20-10-2-1"),
    ("warehouse_b", "warehouse-10-20-10-2-2"),
]
LOAD_CONFIGS = {
    "light": 0.3,
    "heavy": 1.0,
}
FLEET_SIZES = [4, 8]
ARRIVAL_HORIZON = 30
CANDIDATE_COUNT = 3

# TabularQ is only trained on light-load configs; heavy-load is evaluated with
# a fresh (untrained) TabularQ as a baseline, since heavy-load training episodes
# are too long to be practical in this compute budget.
TABQ_TRAIN_LOAD_KEYS = {"light"}
TRAIN_EPISODES = 20                # TabularQ only; DQN/DoubleDQN use D4 checkpoints
EVAL_WINDOW = 20
SEED_OFFSET = 4_000
D4_CHECKPOINT_DIR = Path(
    "results/assignment_experiments/m2_d4_multiseed_reward_fix"
)
D4_TRAIN_SEEDS = (101, 202, 303)
EVAL_SEEDS = list(range(5_000, 5_005))   # 5 matched evaluation seeds

HIDDEN_SIZE = 32
BATCH_SIZE = 16
REPLAY_CAPACITY = 4_000
TARGET_UPDATE_FREQ = 50
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 1_500
DISCOUNT = 0.99
RISK_WEIGHT = 5.0
MAX_EVAL_STEPS = 300               # cap for collapsed policies (~1-2s max per episode)

OUTPUT_DIR = Path(
    "results/assignment_experiments/m2_d5_proposal_maps_reward_fix"
)
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"


def load_robot_starts(
    map_key: str,
    map_name: str,
    fleet_size: int,
    scenario_set: int,
) -> dict[str, tuple[int, int]]:
    """Read the first `fleet_size` distinct start positions from a scenario file."""
    scen_path = DATA_DIR / f"{map_name}-random-{scenario_set}.scen"
    rows = load_scenarios(scen_path)
    starts: dict[str, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for row in rows:
        pos = row["start"]
        assert isinstance(pos, tuple)
        pos = (int(pos[0]), int(pos[1]))
        if pos not in seen:
            seen.add(pos)
            robot_id = f"robot-{len(starts)}"
            starts[robot_id] = pos
        if len(starts) == fleet_size:
            break
    if len(starts) < fleet_size:
        raise ValueError(
            f"Scenario {scen_path} has fewer than {fleet_size} distinct start cells"
        )
    return starts


def make_env(
    warehouse,
    robot_starts: dict[str, tuple[int, int]],
    arrival_rate: float,
    seed: int,
) -> TaskAssignmentEnvironment:
    return TaskAssignmentEnvironment(
        warehouse,
        robot_starts,
        arrival_rate=arrival_rate,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
    )


def load_dqn_agents() -> tuple[dict[str, DQNAgent], dict[str, DoubleDQNAgent]]:
    """Load all corrected-reward D4 seeds for transfer evaluation."""
    dqn_agents = {}
    double_dqn_agents = {}
    for train_seed in D4_TRAIN_SEEDS:
        dqn = DQNAgent(
            hidden_size=HIDDEN_SIZE,
            batch_size=BATCH_SIZE,
            replay_capacity=REPLAY_CAPACITY,
            target_update_frequency=TARGET_UPDATE_FREQ,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay_steps=EPSILON_DECAY,
            discount=DISCOUNT,
            seed=train_seed + 1,
        )
        double_dqn = DoubleDQNAgent(
            hidden_size=HIDDEN_SIZE,
            batch_size=BATCH_SIZE,
            replay_capacity=REPLAY_CAPACITY,
            target_update_frequency=TARGET_UPDATE_FREQ,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay_steps=EPSILON_DECAY,
            discount=DISCOUNT,
            seed=train_seed + 2,
        )
        dqn.load(D4_CHECKPOINT_DIR / f"dqn_seed{train_seed}.npz")
        double_dqn.load(D4_CHECKPOINT_DIR / f"double_dqn_seed{train_seed}.npz")
        dqn_agents[f"dqn_seed{train_seed}"] = dqn
        double_dqn_agents[f"double_dqn_seed{train_seed}"] = double_dqn
    return dqn_agents, double_dqn_agents


def train_tabq(
    warehouse,
    robot_starts: dict[str, tuple[int, int]],
    arrival_rate: float,
    label: str,
) -> tuple[TabularQLearning, list[float]]:
    """Train TabularQ on the proposal map (fast; state space generalises by discretisation)."""
    tabq = TabularQLearning(seed=10)
    env = make_env(warehouse, robot_starts, arrival_rate, seed=0)
    rewards: list[float] = []
    for episode in range(TRAIN_EPISODES):
        rewards.append(tabq.train_episode(env, seed=SEED_OFFSET + episode))
        if (episode + 1) % 10 == 0:
            late = float(np.mean(rewards[-EVAL_WINDOW:]))
            print(f"    [tabq|{label}] ep {episode + 1:3d}: late{EVAL_WINDOW}={late:9.2f}")
    return tabq, rewards


def evaluate_all(
    warehouse,
    robot_starts: dict[str, tuple[int, int]],
    arrival_rate: float,
    tabq: TabularQLearning,
    dqn_agents: dict[str, DQNAgent],
    double_dqn_agents: dict[str, DoubleDQNAgent],
) -> list[dict]:
    policies = {
        "nearest_greedy": NearestRobotGreedy(),
        "risk_aware_greedy": RiskAwareGreedy(risk_weight=RISK_WEIGHT),
        "tabular_q": tabq,
        **dqn_agents,
        **double_dqn_agents,
    }
    rows = []
    for policy_name, policy in policies.items():
        for seed in EVAL_SEEDS:
            env = make_env(warehouse, robot_starts, arrival_rate, seed)
            result = evaluate_policy_episode(
                policy, env, seed=seed, max_steps=MAX_EVAL_STEPS
            )
            rows.append({
                "policy": policy_name,
                "seed": seed,
                "total_reward": round(result.total_reward, 4),
                "steps": result.steps,
                "tasks_assigned": result.tasks_assigned,
                "tasks_completed": result.tasks_completed,
                "tasks_remaining": result.tasks_remaining,
                "throughput_per_tick": round(result.throughput_per_tick, 6),
                "total_sojourn_time": round(result.total_sojourn_time, 4),
                "mean_service_time": (
                    round(result.mean_service_time, 4)
                    if result.mean_service_time is not None
                    else None
                ),
                "truncated": result.truncated,
                "hit_step_cap": result.steps >= MAX_EVAL_STEPS,
            })
    return rows


def print_comparison_table(rows: list[dict]) -> None:
    print(f"  {'Policy':<22} {'Mean reward':>12} {'Mean completed':>15} "
          f"{'Mean service':>13} {'Cap hits':>9}")
    print("  " + "-" * 75)
    by_policy = {}
    for row in rows:
        by_policy.setdefault(row["policy"], []).append(row)
    for policy_name, policy_rows in by_policy.items():
        rewards = [r["total_reward"] for r in policy_rows]
        completed = [r["tasks_completed"] for r in policy_rows]
        sojourns = [r["mean_service_time"] for r in policy_rows if r["mean_service_time"] is not None]
        caps = sum(r["hit_step_cap"] for r in policy_rows)
        mean_sojourn = mean(sojourns) if sojourns else float("nan")
        print(
            f"  {policy_name:<22} {mean(rewards):12.2f} {mean(completed):15.2f} "
            f"{mean_sojourn:13.2f} {caps:9d}"
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== M2-D5 Proposal-map policy evaluation ===")
    print(f"Fleet sizes: {FLEET_SIZES}  lambdas: {LOAD_CONFIGS}  "
          f"tabq_train_episodes: {TRAIN_EPISODES}  horizon: {ARRIVAL_HORIZON}")
    print(f"DQN/DoubleDQN: loaded from D4 checkpoints in {D4_CHECKPOINT_DIR}")
    print()

    # Load D4 checkpoints once — same agents evaluated across all configs
    dqn_agents, double_dqn_agents = load_dqn_agents()
    print(f"Loaded DQN checkpoints: {list(dqn_agents)}")
    print(f"Loaded DoubleDQN checkpoints: {list(double_dqn_agents)}")
    print()

    all_results: dict[str, object] = {"config": {
        "tabq_train_episodes": TRAIN_EPISODES,
        "dqn_checkpoints": [
            str(D4_CHECKPOINT_DIR / f"dqn_seed{seed}.npz")
            for seed in D4_TRAIN_SEEDS
        ],
        "double_dqn_checkpoints": [
            str(D4_CHECKPOINT_DIR / f"double_dqn_seed{seed}.npz")
            for seed in D4_TRAIN_SEEDS
        ],
        "arrival_horizon": ARRIVAL_HORIZON,
        "candidate_count": CANDIDATE_COUNT,
        "load_configs": LOAD_CONFIGS,
        "fleet_sizes": FLEET_SIZES,
        "eval_seeds": EVAL_SEEDS,
        "max_eval_steps": MAX_EVAL_STEPS,
    }, "runs": []}

    for map_key, map_name in MAP_CONFIGS:
        map_path = DATA_DIR / f"{map_name}.map"
        warehouse = load_map(map_path)
        print(f"--- Map: {map_name} ({warehouse.rows}x{warehouse.cols}) ---")

        for fleet_size in FLEET_SIZES:
            robot_starts = load_robot_starts(
                map_key, map_name, fleet_size, scenario_set=1
            )
            for load_label, arrival_rate in LOAD_CONFIGS.items():
                label = f"{map_key}_k{fleet_size}_{load_label}"
                if load_label in TABQ_TRAIN_LOAD_KEYS:
                    print(f"\n  Training TabularQ for {label}  (k={fleet_size}, lambda={arrival_rate})")
                    tabq, tabq_rewards = train_tabq(
                        warehouse, robot_starts, arrival_rate, label
                    )
                    # Save TabularQ training curve
                    curves_path = OUTPUT_DIR / f"training_curves_{label}.csv"
                    with curves_path.open("w", newline="") as fh:
                        writer = csv.writer(fh)
                        writer.writerow(["episode", "tabq_reward"])
                        for ep, reward in enumerate(tabq_rewards):
                            writer.writerow([ep + 1, f"{reward:.4f}"])
                    tabq_signal: dict[str, object] = {
                        "early_mean": round(float(np.mean(tabq_rewards[:EVAL_WINDOW])), 4),
                        "late_mean": round(float(np.mean(tabq_rewards[-EVAL_WINDOW:])), 4),
                        "improved": float(np.mean(tabq_rewards[-EVAL_WINDOW:])) > float(np.mean(tabq_rewards[:EVAL_WINDOW])),
                    }
                else:
                    print(f"\n  Skipping TabularQ training for {label} (heavy load; evaluating untrained)")
                    tabq = TabularQLearning(seed=10)
                    tabq_signal = {"note": "untrained — heavy-load training skipped"}

                # Evaluate all five policies
                print(f"  Evaluating {label}...")
                eval_rows = evaluate_all(
                    warehouse,
                    robot_starts,
                    arrival_rate,
                    tabq,
                    dqn_agents,
                    double_dqn_agents,
                )

                comp_path = OUTPUT_DIR / f"policy_comparison_{label}.csv"
                with comp_path.open("w", newline="") as fh:
                    fieldnames = [
                        "policy", "seed", "total_reward", "steps",
                        "tasks_assigned", "tasks_completed",
                        "tasks_remaining", "throughput_per_tick",
                        "total_sojourn_time", "mean_service_time",
                        "truncated", "hit_step_cap",
                    ]
                    writer = csv.DictWriter(fh, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(eval_rows)

                print(f"  Results for {label}:")
                print_comparison_table(eval_rows)

                all_results["runs"].append({  # type: ignore[union-attr]
                    "run_label": label,
                    "map": map_name,
                    "fleet_size": fleet_size,
                    "arrival_rate": arrival_rate,
                    "tabq_training": tabq_signal,
                })

    summary_path = OUTPUT_DIR / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nSummary saved: {summary_path}")
    print("D5 complete.")


if __name__ == "__main__":
    main()
