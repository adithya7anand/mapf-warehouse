"""M2-R2 direct-on-map DQN training sweep with optional potential shaping."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from mapf_warehouse.assignment import (
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    TaskAssignmentEnvironment,
    evaluate_policy_episode,
)
from mapf_warehouse.benchmarks.movingai import load_map, load_scenarios

DATA_DIR = Path("data/movingai")
OUTPUT_DIR = Path("results/assignment_experiments/m2_r2_direct_training")
MAPS = {
    "warehouse_a": "warehouse-10-20-10-2-1",
    "warehouse_b": "warehouse-10-20-10-2-2",
}
ARRIVAL_RATE = 0.3
ARRIVAL_HORIZON = 30
CANDIDATE_COUNT = 3
EVAL_SEEDS = tuple(range(8_000, 8_010))
TRAIN_SEED = 7_000
MAX_EVAL_STEPS = 300


def robot_starts(map_name: str, fleet_size: int = 4) -> dict[str, tuple[int, int]]:
    rows = load_scenarios(DATA_DIR / f"{map_name}-random-1.scen")
    starts: dict[str, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for row in rows:
        position = row["start"]
        assert isinstance(position, tuple)
        position = int(position[0]), int(position[1])
        if position not in seen:
            starts[f"robot-{len(starts)}"] = position
            seen.add(position)
        if len(starts) == fleet_size:
            break
    if len(starts) != fleet_size:
        raise ValueError(f"scenario has fewer than {fleet_size} distinct starts")
    return starts


def make_environment(warehouse, starts, seed: int) -> TaskAssignmentEnvironment:
    return TaskAssignmentEnvironment(
        warehouse,
        starts,
        arrival_rate=ARRIVAL_RATE,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", choices=(*MAPS, "both"), default="warehouse_a")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--eval-seeds", type=int, default=len(EVAL_SEEDS))
    parser.add_argument(
        "--agents", nargs="+", choices=("dqn", "double_dqn"), default=("dqn",)
    )
    parser.add_argument("--decay-steps", nargs="+", type=int, default=(50_000,))
    parser.add_argument(
        "--shaping-options",
        nargs="+",
        choices=("none", "queue_potential"),
        default=("none",),
    )
    parser.add_argument("--train-seeds", nargs="+", type=int, default=(7_000, 7_001, 7_002))
    args = parser.parse_args()
    if args.episodes <= 0 or args.eval_seeds <= 0:
        parser.error("episodes and eval-seeds must be positive")

    map_keys = tuple(MAPS) if args.map == "both" else (args.map,)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for map_key in map_keys:
        map_name = MAPS[map_key]
        warehouse = load_map(DATA_DIR / f"{map_name}.map")
        starts = robot_starts(map_name)
        for variant in args.agents:
            agent_type = DQNAgent if variant == "dqn" else DoubleDQNAgent
            for decay_steps in args.decay_steps:
                if decay_steps <= 0:
                    parser.error("decay-steps must be positive")
                for shaping in args.shaping_options:
                    for train_seed in args.train_seeds:
                        label = (
                            f"{map_key}_{variant}_eps{decay_steps}_"
                            f"{shaping}_seed{train_seed}"
                        )
                        potential = (
                            (lambda context: -float(len(context.observation.pending_tasks)))
                            if shaping == "queue_potential"
                            else None
                        )
                        agent = agent_type(
                            hidden_size=32,
                            batch_size=16,
                            replay_capacity=4_000,
                            target_update_frequency=50,
                            epsilon_start=1.0,
                            epsilon_end=0.05,
                            epsilon_decay_steps=decay_steps,
                            discount=0.99,
                            shaping_potential=potential,
                            seed=train_seed,
                        )
                        environment = make_environment(warehouse, starts, seed=0)
                        curve_path = OUTPUT_DIR / f"{label}_learning.csv"
                        started = perf_counter()
                        with curve_path.open("w", newline="", encoding="utf-8") as file:
                            writer = csv.writer(file)
                            writer.writerow(
                                ["episode", "raw_reward", "decisions", "updates", "epsilon"]
                            )
                            for episode in range(args.episodes):
                                reward = agent.train_episode(
                                    environment, seed=train_seed + episode
                                )
                                writer.writerow(
                                    [
                                        episode + 1,
                                        f"{reward:.6f}",
                                        agent.decisions,
                                        agent.updates,
                                        f"{agent.epsilon:.8f}",
                                    ]
                                )
                                if (episode + 1) % 50 == 0:
                                    print(
                                        f"{label}: episode {episode + 1}/{args.episodes}; "
                                        f"elapsed={perf_counter() - started:.1f}s",
                                        flush=True,
                                    )
                        checkpoint = OUTPUT_DIR / f"{label}.npz"
                        agent.save(checkpoint)

                        evaluation_rows = []
                        policies = (
                            ("trained", agent),
                            ("nearest_greedy", NearestRobotGreedy()),
                        )
                        for policy_name, policy in policies:
                            for seed in EVAL_SEEDS[: args.eval_seeds]:
                                result = evaluate_policy_episode(
                                    policy,
                                    make_environment(warehouse, starts, seed),
                                    seed=seed,
                                    max_steps=MAX_EVAL_STEPS,
                                )
                                evaluation_rows.append(
                                    {
                                        "policy": policy_name,
                                        "seed": seed,
                                        "raw_reward": result.total_reward,
                                        "tasks_assigned": result.tasks_assigned,
                                        "tasks_completed": result.tasks_completed,
                                        "tasks_remaining": result.tasks_remaining,
                                        "steps": result.steps,
                                        "truncated": result.truncated,
                                    }
                                )
                        evaluation_path = OUTPUT_DIR / f"{label}_evaluation.csv"
                        with evaluation_path.open(
                            "w", newline="", encoding="utf-8"
                        ) as file:
                            writer = csv.DictWriter(
                                file, fieldnames=list(evaluation_rows[0])
                            )
                            writer.writeheader()
                            writer.writerows(evaluation_rows)

                        summary = {
                            "map": map_name,
                            "variant": variant,
                            "arrival_rate": ARRIVAL_RATE,
                            "arrival_horizon": ARRIVAL_HORIZON,
                            "candidate_count": CANDIDATE_COUNT,
                            "episodes": args.episodes,
                            "train_seed": train_seed,
                            "epsilon_decay_steps": decay_steps,
                            "shaping": shaping,
                            "shaping_used_for_evaluation": False,
                            "training_seconds": perf_counter() - started,
                            "checkpoint": str(checkpoint),
                        }
                        with curve_path.open(encoding="utf-8") as file:
                            raw_rewards = [
                                float(row[1]) for row in list(csv.reader(file))[1:]
                            ]
                        window = min(30, len(raw_rewards))
                        summary["early_mean_raw_reward"] = mean(raw_rewards[:window])
                        summary["late_mean_raw_reward"] = mean(raw_rewards[-window:])
                        by_policy = {
                            policy_name: [
                                row
                                for row in evaluation_rows
                                if row["policy"] == policy_name
                            ]
                            for policy_name in ("trained", "nearest_greedy")
                        }
                        summary["evaluation"] = {
                            policy_name: {
                                "mean_reward": mean(
                                    row["raw_reward"] for row in rows
                                ),
                                "mean_assigned": mean(
                                    row["tasks_assigned"] for row in rows
                                ),
                                "mean_completed": mean(
                                    row["tasks_completed"] for row in rows
                                ),
                                "mean_remaining": mean(
                                    row["tasks_remaining"] for row in rows
                                ),
                                "truncated_runs": sum(
                                    row["truncated"] for row in rows
                                ),
                            }
                            for policy_name, rows in by_policy.items()
                        }
                        summary_path = OUTPUT_DIR / f"{label}_summary.json"
                        summary_path.write_text(
                            json.dumps(summary, indent=2), encoding="utf-8"
                        )
                        print(f"Completed {label}: {summary}", flush=True)


if __name__ == "__main__":
    main()
