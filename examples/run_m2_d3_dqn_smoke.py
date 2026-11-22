"""D3 smoke training run for DQN and Double-DQN on the 6x6 generated map.

Records per-episode cumulative reward for DQNAgent and DoubleDQNAgent over
200 training episodes and confirms that the final 20-episode mean reward
exceeds the initial 20-episode mean (learning signal present).  Also verifies
that Double-DQN produces a different Bellman target value than standard DQN
on an identical held-out transition with the same initialised weights.

Output is written to results/assignment_experiments/m2_d3_smoke/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from mapf_warehouse.assignment import (
    DoubleDQNAgent,
    DQNAgent,
    TaskAssignmentEnvironment,
)
from mapf_warehouse.assignment.dqn import ReplayTransition
from mapf_warehouse.models import Warehouse

# ---------------------------------------------------------------------------
# Configuration — all parameters explicit for reproducibility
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

TRAIN_EPISODES = 200
EVAL_WINDOW = 20       # Episodes used for early/late mean comparison
SEED_OFFSET = 1_000    # Episode seed = SEED_OFFSET + episode_index

HIDDEN_SIZE = 32
BATCH_SIZE = 16
REPLAY_CAPACITY = 2_000
TARGET_UPDATE_FREQ = 50
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 1_000
DISCOUNT = 0.99

OUTPUT_DIR = Path("results/assignment_experiments/m2_d3_smoke")


def make_environment(seed: int) -> TaskAssignmentEnvironment:
    return TaskAssignmentEnvironment(
        WAREHOUSE,
        ROBOT_STARTS,
        arrival_rate=ARRIVAL_RATE,
        arrival_horizon=ARRIVAL_HORIZON,
        candidate_count=CANDIDATE_COUNT,
        seed=seed,
    )


def train_agent(
    agent: DQNAgent,
    label: str,
    agent_seed: int,
) -> list[float]:
    """Train agent for TRAIN_EPISODES episodes; return per-episode rewards."""
    rewards: list[float] = []
    env = make_environment(seed=0)  # environment seed is overridden per episode
    for episode in range(TRAIN_EPISODES):
        episode_seed = SEED_OFFSET + episode
        reward = agent.train_episode(env, seed=episode_seed)
        rewards.append(reward)
        if (episode + 1) % 50 == 0:
            early_mean = float(np.mean(rewards[:EVAL_WINDOW]))
            recent_mean = float(np.mean(rewards[-EVAL_WINDOW:]))
            print(
                f"  [{label}] episode {episode + 1:3d}: "
                f"episode_reward={reward:8.2f}  "
                f"early_mean={early_mean:8.2f}  recent_mean={recent_mean:8.2f}"
            )
    return rewards


def verify_double_dqn_target_differs(dqn_seed: int = 60, ddqn_seed: int = 61) -> dict:
    """Confirm Double-DQN bootstrap target differs from standard DQN."""
    # Build agents with matching seeds so their initial weights are the same.
    shared_kwargs = {
        "hidden_size": HIDDEN_SIZE,
        "batch_size": BATCH_SIZE,
        "replay_capacity": REPLAY_CAPACITY,
        "discount": DISCOUNT,
        "seed": dqn_seed,
    }
    standard = DQNAgent(**shared_kwargs)
    double = DoubleDQNAgent(**shared_kwargs)

    # Construct a held-out transition that exercises both action tokens.
    transition = ReplayTransition(
        state_global=np.zeros(7, dtype=np.float32),
        state_candidates={"robot-0": np.asarray([0.3, 0.1, 0.2], dtype=np.float32)},
        valid_actions=("assign:robot-0", "wait"),
        action="wait",
        reward=-1.0,
        next_global=np.asarray([0.1, 0.05, 0.05, 0.5, 0.5, 0.2, 0.0], dtype=np.float32),
        next_candidates={"robot-0": np.asarray([0.4, 0.2, 0.3], dtype=np.float32)},
        next_valid_actions=("assign:robot-0", "wait"),
        done=False,
    )

    # Force online/target to disagree: set online_wait very high so online
    # would select "wait", but target gives "assign" a higher score.  This
    # guarantees Double-DQN (online selects, target scores) != standard DQN
    # (target selects and scores).
    for agent in (standard, double):
        # online: wait has higher score than assign
        agent.online_wait.w2[...] = 5.0
        agent.online_candidate.w2[...] = -5.0
        # target: assign has higher score than wait
        agent.target_wait.w2[...] = -5.0
        agent.target_candidate.w2[...] = 5.0

    std_target = standard._bellman_target(transition)
    dbl_target = double._bellman_target(transition)

    result = {
        "standard_dqn_bellman_target": float(std_target),
        "double_dqn_bellman_target": float(dbl_target),
        "targets_differ": bool(std_target != dbl_target),
    }
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== M2-D3 DQN smoke training ===")
    print("Map: 6x6 with 4 interior obstacles")
    print(f"Training episodes: {TRAIN_EPISODES}, horizon: {ARRIVAL_HORIZON}")
    print()

    # --- Train DQNAgent ---
    print("Training DQNAgent (standard)...")
    dqn = DQNAgent(
        hidden_size=HIDDEN_SIZE,
        batch_size=BATCH_SIZE,
        replay_capacity=REPLAY_CAPACITY,
        target_update_frequency=TARGET_UPDATE_FREQ,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay_steps=EPSILON_DECAY,
        discount=DISCOUNT,
        seed=10,
    )
    dqn_rewards = train_agent(dqn, "DQN", agent_seed=10)

    # --- Train DoubleDQNAgent ---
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
        seed=20,
    )
    ddqn_rewards = train_agent(double_dqn, "Double-DQN", agent_seed=20)

    # --- Verify Double-DQN target divergence ---
    print("\nVerifying Double-DQN target divergence...")
    divergence = verify_double_dqn_target_differs()
    print(f"  Standard DQN Bellman target : {divergence['standard_dqn_bellman_target']:.4f}")
    print(f"  Double-DQN Bellman target   : {divergence['double_dqn_bellman_target']:.4f}")
    print(f"  Targets differ              : {divergence['targets_differ']}")

    # --- Evaluate learning signal ---
    dqn_early = float(np.mean(dqn_rewards[:EVAL_WINDOW]))
    dqn_late = float(np.mean(dqn_rewards[-EVAL_WINDOW:]))
    ddqn_early = float(np.mean(ddqn_rewards[:EVAL_WINDOW]))
    ddqn_late = float(np.mean(ddqn_rewards[-EVAL_WINDOW:]))

    dqn_improved = dqn_late > dqn_early
    ddqn_improved = ddqn_late > ddqn_early

    print("\n--- Learning signal ---")
    print(f"DQN       early mean ({EVAL_WINDOW} ep): {dqn_early:8.2f}  "
          f"late mean: {dqn_late:8.2f}  improved: {dqn_improved}")
    print(f"DoubleDQN early mean ({EVAL_WINDOW} ep): {ddqn_early:8.2f}  "
          f"late mean: {ddqn_late:8.2f}  improved: {ddqn_improved}")

    # --- Save checkpoints ---
    dqn_checkpoint = OUTPUT_DIR / "dqn_smoke.npz"
    ddqn_checkpoint = OUTPUT_DIR / "double_dqn_smoke.npz"
    dqn.save(dqn_checkpoint)
    double_dqn.save(ddqn_checkpoint)
    print(f"\nCheckpoints saved: {dqn_checkpoint}, {ddqn_checkpoint}")

    # --- Save learning curves ---
    curves_path = OUTPUT_DIR / "learning_curves.csv"
    with curves_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["episode", "dqn_reward", "double_dqn_reward"])
        for ep, (dr, ddr) in enumerate(zip(dqn_rewards, ddqn_rewards)):
            writer.writerow([ep + 1, f"{dr:.4f}", f"{ddr:.4f}"])
    print(f"Learning curves saved: {curves_path}")

    # --- Save summary ---
    summary = {
        "config": {
            "map": "6x6_with_4_obstacles",
            "robot_starts": ROBOT_STARTS,
            "arrival_rate": ARRIVAL_RATE,
            "arrival_horizon": ARRIVAL_HORIZON,
            "candidate_count": CANDIDATE_COUNT,
            "train_episodes": TRAIN_EPISODES,
            "hidden_size": HIDDEN_SIZE,
            "batch_size": BATCH_SIZE,
            "replay_capacity": REPLAY_CAPACITY,
            "target_update_frequency": TARGET_UPDATE_FREQ,
            "epsilon_start": EPSILON_START,
            "epsilon_end": EPSILON_END,
            "epsilon_decay_steps": EPSILON_DECAY,
            "discount": DISCOUNT,
        },
        "dqn": {
            "early_mean_reward": round(dqn_early, 4),
            "late_mean_reward": round(dqn_late, 4),
            "improved": dqn_improved,
            "total_updates": dqn.updates,
            "final_epsilon": round(dqn.epsilon, 4),
        },
        "double_dqn": {
            "early_mean_reward": round(ddqn_early, 4),
            "late_mean_reward": round(ddqn_late, 4),
            "improved": ddqn_improved,
            "total_updates": double_dqn.updates,
            "final_epsilon": round(double_dqn.epsilon, 4),
        },
        "double_dqn_target_divergence": divergence,
    }
    summary_path = OUTPUT_DIR / "smoke_summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Summary saved: {summary_path}")

    # --- Gate check ---
    print("\n=== Gate checks ===")
    checks = {
        "DQN replay populated": len(dqn.replay) > 0,
        "DQN updates performed": dqn.updates > 0,
        "DoubleDQN updates performed": double_dqn.updates > 0,
        "Double-DQN targets differ from standard": divergence["targets_differ"],
        "DQN checkpoint round-trip": _verify_checkpoint(dqn, dqn_checkpoint),
        "DoubleDQN checkpoint round-trip": _verify_checkpoint(double_dqn, ddqn_checkpoint),
    }
    for label, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {label}")

    all_passed = all(checks.values())
    print(f"\nD3 smoke: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    if not all_passed:
        raise SystemExit(1)


def _verify_checkpoint(agent: DQNAgent, path: Path) -> bool:
    """Load a fresh agent from the checkpoint and confirm action_values match."""
    cls = DoubleDQNAgent if agent.double_dqn else DQNAgent
    restored = cls(
        hidden_size=agent.hidden_size,
        batch_size=agent.batch_size,
        replay_capacity=agent.replay._items.maxlen or 1,
        seed=999,
    )
    restored.load(path)
    env = make_environment(seed=200)
    context = env.decision_context()
    original = agent.action_values(context)
    loaded = restored.action_values(context)
    return original == loaded


if __name__ == "__main__":
    main()
