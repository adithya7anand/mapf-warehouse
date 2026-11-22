"""M2-D4 multi-seed small-map policy evaluation.

Trains Tabular Q, DQN, and Double DQN on matched task streams across several
training seeds, then evaluates them and both greedy baselines on common seeds.
Reports direct service-time measurements, throughput, remaining work, and caps.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from mapf_warehouse.assignment import (
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    RiskAwareGreedy,
    TabularQLearning,
    evaluate_policy_episode,
)
from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment
from mapf_warehouse.models import Warehouse

WAREHOUSE = Warehouse(
    rows=6,
    cols=6,
    obstacles={(2, 2), (2, 3), (3, 2), (3, 3)},
)
ROBOT_STARTS = {"robot-0": (0, 0), "robot-1": (5, 5)}
ARRIVAL_RATE = 0.5
ARRIVAL_HORIZON = 20
CANDIDATE_COUNT = 2
DEFAULT_TRAIN_SEEDS = (101, 202, 303)
DEFAULT_EVAL_SEEDS = tuple(range(3000, 3010))
DEFAULT_OUTPUT_DIR = Path(
    "results/assignment_experiments/m2_d4_multiseed_reward_fix"
)


def make_env(seed: int) -> TaskAssignmentEnvironment:
    return TaskAssignmentEnvironment(
        WAREHOUSE,
        ROBOT_STARTS,
        arrival_rate=ARRIVAL_RATE,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
    )


def train(agent, *, episodes: int, seed: int, label: str) -> list[float]:
    rewards = [agent.train_episode(make_env(0), seed=seed + i) for i in range(episodes)]
    print(
        f"  {label}: first30={mean(rewards[: min(30, episodes)]):.2f}, "
        f"last30={mean(rewards[-min(30, episodes):]):.2f}",
        flush=True,
    )
    return rewards


def build_agents(seed: int):
    return {
        "tabular_q": TabularQLearning(seed=seed),
        "dqn": DQNAgent(
            hidden_size=32,
            batch_size=16,
            replay_capacity=4000,
            target_update_frequency=50,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay_steps=2000,
            discount=0.99,
            seed=seed + 1,
        ),
        "double_dqn": DoubleDQNAgent(
            hidden_size=32,
            batch_size=16,
            replay_capacity=4000,
            target_update_frequency=50,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay_steps=2000,
            discount=0.99,
            seed=seed + 2,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    curve_rows: list[dict[str, object]] = []
    eval_rows: list[dict[str, object]] = []
    for train_seed in args.train_seeds:
        print(f"Training seed {train_seed} ({args.episodes} episodes)", flush=True)
        agents = build_agents(train_seed)
        for name, agent in agents.items():
            print(f"  {name} training", flush=True)
            rewards = train(
                agent,
                episodes=args.episodes,
                seed=100_000 + train_seed * 10 + 2_000,
                label=name,
            )
            curve_rows.extend(
                {
                    "train_seed": train_seed,
                    "policy": name,
                    "episode": index + 1,
                    "raw_reward": reward,
                }
                for index, reward in enumerate(rewards)
            )
            if name in {"dqn", "double_dqn"}:
                agent.save(args.output_dir / f"{name}_seed{train_seed}.npz")

        policies = {
            "nearest_greedy": NearestRobotGreedy(),
            "risk_aware_greedy": RiskAwareGreedy(risk_weight=5.0),
            **agents,
        }
        for policy_name, policy in policies.items():
            for eval_seed in args.eval_seeds:
                result = evaluate_policy_episode(
                    policy, make_env(eval_seed), seed=eval_seed
                )
                eval_rows.append(
                    {
                        "train_seed": train_seed,
                        "policy": policy_name,
                        "eval_seed": eval_seed,
                        "total_reward": result.total_reward,
                        "steps": result.steps,
                        "tasks_assigned": result.tasks_assigned,
                        "tasks_completed": result.tasks_completed,
                        "tasks_remaining": result.tasks_remaining,
                        "throughput_per_tick": result.throughput_per_tick,
                        "total_sojourn_time": result.total_sojourn_time,
                        "mean_service_time": result.mean_service_time,
                        "truncated": result.truncated,
                    }
                )

    def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output_dir / "learning_curves.csv", curve_rows)
    write_csv(args.output_dir / "policy_comparison.csv", eval_rows)

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in eval_rows:
        grouped[str(row["policy"])].append(row)
    aggregate = {}
    for policy_name, rows in grouped.items():
        service_times = [
            float(row["mean_service_time"])
            for row in rows
            if row["mean_service_time"] is not None
        ]
        aggregate[policy_name] = {
            "episodes": len(rows),
            "mean_reward": mean(float(row["total_reward"]) for row in rows),
            "mean_completed": mean(int(row["tasks_completed"]) for row in rows),
            "mean_throughput_per_tick": mean(
                float(row["throughput_per_tick"]) for row in rows
            ),
            "mean_service_time": mean(service_times) if service_times else None,
            "mean_remaining": mean(int(row["tasks_remaining"]) for row in rows),
            "truncated_runs": sum(bool(row["truncated"]) for row in rows),
        }

    learning_signal = {}
    for policy_name in ("tabular_q", "dqn", "double_dqn"):
        by_seed = []
        for train_seed in args.train_seeds:
            rewards = [
                float(row["raw_reward"])
                for row in curve_rows
                if row["policy"] == policy_name and row["train_seed"] == train_seed
            ]
            window = min(30, len(rewards))
            first = mean(rewards[:window])
            last = mean(rewards[-window:])
            by_seed.append(
                {"train_seed": train_seed, "early_mean": first, "late_mean": last}
            )
        learning_signal[policy_name] = by_seed

    summary = {
        "config": {
            "map": "6x6_with_4_obstacles",
            "arrival_rate": ARRIVAL_RATE,
            "arrival_horizon": ARRIVAL_HORIZON,
            "candidate_count": CANDIDATE_COUNT,
            "training_episodes": args.episodes,
            "training_seeds": args.train_seeds,
            "evaluation_seeds": args.eval_seeds,
        },
        "learning_signal_by_training_seed": learning_signal,
        "evaluation_aggregate": aggregate,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
