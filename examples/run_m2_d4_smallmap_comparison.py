"""D4 — Small-map policy comparison.

Trains DQNAgent, DoubleDQNAgent, and TabularQLearning on the 6x6 generated map
for a configured number of episodes, then evaluates all five policies (including
NearestRobotGreedy and RiskAwareGreedy) on matched evaluation seeds.

Outputs:
  results/assignment_experiments/m2_d4_smallmap/
    learning_curves.csv          -- per-episode reward for each learner
    policy_comparison.csv        -- per-seed metrics for all five policies
    summary.json                 -- config, learning-signal check, aggregate table
"""

from __future__ import annotations

import csv
import json
import math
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
from mapf_warehouse.models import Warehouse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WAREHOUSE = Warehouse(
    rows=6,
    cols=6,
    obstacles={(2, 2), (2, 3), (3, 2), (3, 3)},
)
ROBOT_STARTS = {"robot-0": (0, 0), "robot-1": (5, 5)}
ARRIVAL_RATE = 0.5
ARRIVAL_HORIZON = 20
CANDIDATE_COUNT = 2

TRAIN_EPISODES = 300
EVAL_WINDOW = 30          # episodes for early/late mean comparison
SEED_OFFSET = 2_000       # episode seed = SEED_OFFSET + episode_index
EVAL_SEEDS = list(range(3_000, 3_010))   # 10 matched evaluation seeds

HIDDEN_SIZE = 32
BATCH_SIZE = 16
REPLAY_CAPACITY = 4_000
TARGET_UPDATE_FREQ = 50
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 2_000
DISCOUNT = 0.99
RISK_WEIGHT = 5.0         # for RiskAwareGreedy; zero-risk env so this has no effect

OUTPUT_DIR = Path("results/assignment_experiments/m2_d4_smallmap")


def make_env(seed: int) -> TaskAssignmentEnvironment:
    return TaskAssignmentEnvironment(
        WAREHOUSE,
        ROBOT_STARTS,
        arrival_rate=ARRIVAL_RATE,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
    )


def train_learner(agent, label: str) -> list[float]:
    env = make_env(seed=0)  # env seed overridden per episode
    rewards: list[float] = []
    for episode in range(TRAIN_EPISODES):
        reward = agent.train_episode(env, seed=SEED_OFFSET + episode)
        rewards.append(reward)
        if (episode + 1) % 50 == 0:
            early = float(np.mean(rewards[:EVAL_WINDOW]))
            recent = float(np.mean(rewards[-EVAL_WINDOW:]))
            print(
                f"  [{label}] ep {episode + 1:4d}: "
                f"reward={reward:9.2f}  "
                f"early{EVAL_WINDOW}={early:9.2f}  "
                f"late{EVAL_WINDOW}={recent:9.2f}"
            )
    return rewards


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== M2-D4 Small-map policy comparison ===")
    print(f"Map: 6x6  robots: {list(ROBOT_STARTS)}  lambda={ARRIVAL_RATE}  "
          f"horizon={ARRIVAL_HORIZON}  train_episodes={TRAIN_EPISODES}")
    print(f"Eval seeds: {EVAL_SEEDS}")
    print()

    # ------------------------------------------------------------------
    # Train the three learners
    # ------------------------------------------------------------------
    print("Training TabularQLearning...")
    tabq = TabularQLearning(seed=10)
    tabq_rewards = train_learner(tabq, "TabularQ")

    print("\nTraining DQNAgent...")
    dqn = DQNAgent(
        hidden_size=HIDDEN_SIZE,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        target_update_frequency=TARGET_UPDATE_FREQ,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay_steps=EPSILON_DECAY,
        discount=DISCOUNT,
        seed=20,
    )
    dqn_rewards = train_learner(dqn, "DQN")

    print("\nTraining DoubleDQNAgent...")
    double_dqn = DoubleDQNAgent(
        hidden_size=HIDDEN_SIZE,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        target_update_frequency=TARGET_UPDATE_FREQ,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay_steps=EPSILON_DECAY,
        discount=DISCOUNT,
        seed=30,
    )
    double_dqn_rewards = train_learner(double_dqn, "DoubleDQN")

    # ------------------------------------------------------------------
    # Save learning curves
    # ------------------------------------------------------------------
    curves_path = OUTPUT_DIR / "learning_curves.csv"
    with curves_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["episode", "tabq_reward", "dqn_reward", "double_dqn_reward"])
        for ep, (tq, dq, ddq) in enumerate(
            zip(tabq_rewards, dqn_rewards, double_dqn_rewards)
        ):
            writer.writerow([ep + 1, f"{tq:.4f}", f"{dq:.4f}", f"{ddq:.4f}"])
    print(f"\nLearning curves saved: {curves_path}")

    # ------------------------------------------------------------------
    # Save checkpoints
    # ------------------------------------------------------------------
    dqn.save(OUTPUT_DIR / "dqn_smallmap.npz")
    double_dqn.save(OUTPUT_DIR / "double_dqn_smallmap.npz")
    print(f"Checkpoints saved under {OUTPUT_DIR}/")

    # ------------------------------------------------------------------
    # Evaluate all five policies on matched seeds
    # ------------------------------------------------------------------
    print("\nEvaluating all policies on matched seeds...")
    policies = {
        "nearest_greedy": NearestRobotGreedy(),
        "risk_aware_greedy": RiskAwareGreedy(risk_weight=RISK_WEIGHT),
        "tabular_q": tabq,
        "dqn": dqn,
        "double_dqn": double_dqn,
    }

    comparison_rows: list[dict] = []
    for policy_name, policy in policies.items():
        for seed in EVAL_SEEDS:
            result = evaluate_policy_episode(policy, make_env(seed), seed=seed)
            mean_sojourn = (
                -result.total_reward / max(1, result.tasks_completed)
                if result.tasks_completed > 0
                else float("nan")
            )
            comparison_rows.append({
                "policy": policy_name,
                "seed": seed,
                "total_reward": round(result.total_reward, 4),
                "steps": result.steps,
                "tasks_assigned": result.tasks_assigned,
                "tasks_completed": result.tasks_completed,
                "approx_mean_sojourn": round(mean_sojourn, 4) if result.tasks_completed > 0 else "nan",
            })

    comp_path = OUTPUT_DIR / "policy_comparison.csv"
    with comp_path.open("w", newline="") as fh:
        fieldnames = [
            "policy", "seed", "total_reward", "steps",
            "tasks_assigned", "tasks_completed", "approx_mean_sojourn",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison_rows)
    print(f"Policy comparison saved: {comp_path}")

    # ------------------------------------------------------------------
    # Build summary table
    # ------------------------------------------------------------------
    print("\n--- Policy comparison (mean over eval seeds) ---")
    print(f"{'Policy':<22} {'Mean reward':>12} {'Mean completed':>15} "
          f"{'Mean sojourn':>13}")
    print("-" * 65)

    agg: dict[str, dict] = {}
    for row in comparison_rows:
        p = row["policy"]
        if p not in agg:
            agg[p] = {"rewards": [], "completed": [], "sojourn": []}
        agg[p]["rewards"].append(row["total_reward"])
        agg[p]["completed"].append(row["tasks_completed"])
        if row["approx_mean_sojourn"] != "nan":
            agg[p]["sojourn"].append(float(row["approx_mean_sojourn"]))

    summary_table = []
    for policy_name, data in agg.items():
        mean_reward = mean(data["rewards"])
        mean_completed = mean(data["completed"])
        mean_sojourn = mean(data["sojourn"]) if data["sojourn"] else float("nan")
        print(f"{policy_name:<22} {mean_reward:12.2f} {mean_completed:15.2f} "
              f"{mean_sojourn:13.2f}")
        summary_table.append({
            "policy": policy_name,
            "mean_reward": round(mean_reward, 4),
            "mean_completed": round(mean_completed, 4),
            "mean_approx_sojourn": (
                round(mean_sojourn, 4) if not math.isnan(mean_sojourn) else None
            ),
        })

    # ------------------------------------------------------------------
    # Learning signal check
    # ------------------------------------------------------------------
    signal = {}
    for label, rewards in [
        ("tabq", tabq_rewards),
        ("dqn", dqn_rewards),
        ("double_dqn", double_dqn_rewards),
    ]:
        early = float(np.mean(rewards[:EVAL_WINDOW]))
        late = float(np.mean(rewards[-EVAL_WINDOW:]))
        signal[label] = {
            "early_mean": round(early, 4),
            "late_mean": round(late, 4),
            "improved": late > early,
        }
    print("\n--- Learning signal ---")
    for label, info in signal.items():
        flag = "✓" if info["improved"] else "✗"
        print(f"  {label:<12} early={info['early_mean']:9.2f}  "
              f"late={info['late_mean']:9.2f}  improved={flag}")

    # ------------------------------------------------------------------
    # Save summary JSON
    # ------------------------------------------------------------------
    summary = {
        "config": {
            "map": "6x6_with_4_obstacles",
            "arrival_rate": ARRIVAL_RATE,
            "arrival_horizon": ARRIVAL_HORIZON,
            "candidate_count": CANDIDATE_COUNT,
            "train_episodes": TRAIN_EPISODES,
            "eval_seeds": EVAL_SEEDS,
            "hidden_size": HIDDEN_SIZE,
            "batch_size": BATCH_SIZE,
            "replay_capacity": REPLAY_CAPACITY,
            "target_update_frequency": TARGET_UPDATE_FREQ,
            "epsilon_start": EPSILON_START,
            "epsilon_end": EPSILON_END,
            "epsilon_decay_steps": EPSILON_DECAY,
            "discount": DISCOUNT,
        },
        "learning_signal": signal,
        "policy_comparison_mean": summary_table,
    }
    summary_path = OUTPUT_DIR / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nSummary saved: {summary_path}")
    print("\nD4 complete.")


if __name__ == "__main__":
    main()
