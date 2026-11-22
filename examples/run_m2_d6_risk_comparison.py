"""M2-D6 — M1 risk and M3 rolling-planner integration comparison.

Evaluates assignment policies with M3 rolling WHCA* on both proposal maps:
  - no_risk:   risk_at always returns 0 (baseline)
  - hmm_risk:  risk_at = RiskMap.risk using the M1-C3 learned model, updated
               from synthetic observations each tick
  - oracle:    true hidden-state risk is used only by M3 planner costs;
               assignment features continue to use the learned M1 RiskMap.

The same warehouse, robot starts, seeds, and task streams are used across all
three conditions.  A single SimulationEnvironment warms up the RiskMap for
10 steps before the assignment episode begins, using the same seed so the
hidden congestion process is identical across conditions.

Outputs:
  results/assignment_experiments/m2_d6_integrated_whca_balanced_risk/
    risk_condition_{map_key}_{load_label}.csv   -- per-seed per-policy per-condition
    summary.json                                -- aggregate table and config
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from mapf_warehouse.assignment import (
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
    evaluate_policy_episode,
)
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map, load_scenarios
from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.probabilistic.io import load_hmm_model
from mapf_warehouse.simulation.environment import SimulationEnvironment

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path("data/movingai")
SEGMENT_MAPPING_DIR = Path("results/m3_d5_proposal_maps/segment_mappings")
LEARNED_MODEL_PATH = Path("results/hmm_segment_learning_m1_c3/learned_model.json")
D4_CHECKPOINT_DIR = Path(
    "results/assignment_experiments/m2_d4_multiseed_reward_fix"
)
D4_TRAIN_SEEDS = (101, 202, 303)

MAP_CONFIGS = [
    ("warehouse_a", "warehouse-10-20-10-2-1"),
    ("warehouse_b", "warehouse-10-20-10-2-2"),
]

LOAD_CONFIGS = {
    "light": 0.3,
}
FLEET_SIZE = 4
ARRIVAL_HORIZON = 5
CANDIDATE_COUNT = 3
WARMUP_STEPS = 10
MISSING_PROBABILITY = 0.1
RISK_WEIGHT = 5.0
PLANNING_RISK_WEIGHT = 0.3
RISK_WAIT_PENALTY = 1.0 + PLANNING_RISK_WEIGHT

EVAL_SEEDS = [6_000, 6_001]  # 2 matched integration seeds
MAX_EVAL_STEPS = 250

HIDDEN_SIZE = 32
BATCH_SIZE = 16
REPLAY_CAPACITY = 4_000
TARGET_UPDATE_FREQ = 50
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 1_500
DISCOUNT = 0.99

OUTPUT_DIR = Path(
    "results/assignment_experiments/m2_d6_integrated_whca_balanced_risk"
)


def read_segment_mapping(path: Path) -> dict[tuple[int, int], str]:
    mapping: dict[tuple[int, int], str] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mapping[(int(row["row"]), int(row["col"]))] = row["segment_id"]
    return mapping


def load_robot_starts(map_name: str, fleet_size: int) -> dict[str, tuple[int, int]]:
    scen_path = DATA_DIR / f"{map_name}-random-1.scen"
    rows = load_scenarios(scen_path)
    starts: dict[str, tuple[int, int]] = {}
    seen: set[tuple[int, int]] = set()
    for row in rows:
        pos = (int(row["start"][0]), int(row["start"][1]))  # type: ignore[index]
        if pos not in seen:
            seen.add(pos)
            starts[f"robot-{len(starts)}"] = pos
        if len(starts) == fleet_size:
            break
    return starts


def warmup_risk_map(
    warehouse,
    mapping: dict[tuple[int, int], str],
    learned_model: HMMModel,
    seed: int,
) -> tuple[RiskMap, dict[tuple[int, int], float]]:
    """Warm up a segment-level RiskMap and return (risk_map, oracle_risk_dict)."""
    sim = SimulationEnvironment(
        warehouse,
        seed=seed,
        missing_probability=MISSING_PROBABILITY,
        model=HMMModel(),          # generator uses default model
        risk_model=learned_model,  # estimator uses learned model
        cell_to_segment=mapping,
    )
    for _ in range(WARMUP_STEPS):
        sim.step()

    # Oracle risk: 1.0 if hidden state is CONGESTED or BLOCKED, else 0.0
    oracle_risk: dict[tuple[int, int], float] = {
        pos: float(state != "FREE")
        for pos, state in sim.last_hidden_states.items()
    }
    return sim.risk_map, oracle_risk


def evaluate_condition(
    warehouse,
    robot_starts: dict[str, tuple[int, int]],
    arrival_rate: float,
    risk_at_fn,
    policies: dict,
    condition_name: str,
    planning_risk_at_fn=None,
) -> list[dict]:
    rows = []
    for policy_name, policy in policies.items():
        for seed in EVAL_SEEDS:
            env = TaskAssignmentEnvironment(
                warehouse,
                robot_starts,
                arrival_rate=arrival_rate,
                arrival_horizon=ARRIVAL_HORIZON,
                candidate_count=CANDIDATE_COUNT,
                seed=seed,
                risk_at=risk_at_fn,
                planning_risk_at=planning_risk_at_fn,
                rolling_planner="whca_star",
                rolling_window=5,
                planning_risk_weight=(
                    PLANNING_RISK_WEIGHT if planning_risk_at_fn else 0.0
                ),
                planning_risk_wait_penalty=(
                    RISK_WAIT_PENALTY if planning_risk_at_fn else 0.0
                ),
            )
            result = evaluate_policy_episode(
                policy, env, seed=seed, max_steps=MAX_EVAL_STEPS
            )
            sojourn = result.mean_service_time
            rows.append({
                "condition": condition_name,
                "policy": policy_name,
                "seed": seed,
                "total_reward": round(result.total_reward, 4),
                "steps": result.steps,
                "tasks_assigned": result.tasks_assigned,
                "tasks_completed": result.tasks_completed,
                "tasks_remaining": result.tasks_remaining,
                "planning_failures": result.planning_failures,
                "throughput_per_tick": round(result.throughput_per_tick, 6),
                "total_sojourn_time": round(result.total_sojourn_time, 4),
                "mean_service_time": round(sojourn, 4) if sojourn is not None else None,
                "truncated": result.truncated,
                "hit_step_cap": result.steps >= MAX_EVAL_STEPS,
            })
    return rows


def print_condition_table(all_rows: list[dict], policies: dict) -> None:
    conditions = list(dict.fromkeys(r["condition"] for r in all_rows))
    policy_names = list(policies)
    print(f"  {'Policy':<22} " + "  ".join(
        f"{c:<30}" for c in conditions
    ))
    print(f"  {'':22} " + "  ".join(
        f"{'reward':>10} {'compl':>5} {'sojourn':>8} {'caps':>5}"
        for _ in conditions
    ))
    print("  " + "-" * (22 + len(conditions) * 32))
    for pname in policy_names:
        parts = []
        for cond in conditions:
            subset = [r for r in all_rows if r["condition"] == cond and r["policy"] == pname]
            mr = mean(r["total_reward"] for r in subset)
            mc = mean(r["tasks_completed"] for r in subset)
            sj_vals = [r["mean_service_time"] for r in subset if r["mean_service_time"] is not None]
            ms = mean(sj_vals) if sj_vals else float("nan")
            caps = sum(r["hit_step_cap"] for r in subset)
            parts.append(f"{mr:10.1f} {mc:5.1f} {ms:8.1f} {caps:5d}")
        print(f"  {pname:<22} " + "  ".join(parts))


def load_dqn_agents() -> tuple[dict[str, DQNAgent], dict[str, DoubleDQNAgent]]:
    dqn_agents = {}
    double_dqn_agents = {}
    for train_seed in D4_TRAIN_SEEDS:
        dqn = DQNAgent(
            hidden_size=HIDDEN_SIZE, batch_size=BATCH_SIZE,
            replay_capacity=REPLAY_CAPACITY, target_update_frequency=TARGET_UPDATE_FREQ,
            epsilon_start=EPSILON_START, epsilon_end=EPSILON_END,
            epsilon_decay_steps=EPSILON_DECAY, discount=DISCOUNT, seed=train_seed + 1,
        )
        double_dqn = DoubleDQNAgent(
            hidden_size=HIDDEN_SIZE, batch_size=BATCH_SIZE,
            replay_capacity=REPLAY_CAPACITY, target_update_frequency=TARGET_UPDATE_FREQ,
            epsilon_start=EPSILON_START, epsilon_end=EPSILON_END,
            epsilon_decay_steps=EPSILON_DECAY, discount=DISCOUNT, seed=train_seed + 2,
        )
        dqn.load(D4_CHECKPOINT_DIR / f"dqn_seed{train_seed}.npz")
        double_dqn.load(D4_CHECKPOINT_DIR / f"double_dqn_seed{train_seed}.npz")
        dqn_agents[f"dqn_seed{train_seed}"] = dqn
        double_dqn_agents[f"double_dqn_seed{train_seed}"] = double_dqn
    return dqn_agents, double_dqn_agents


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== M2-D6 Risk condition comparison ===")
    print("Conditions: no_risk | hmm_risk | oracle")
    print(f"Fleet size: {FLEET_SIZE}  eval seeds: {EVAL_SEEDS}  "
          f"warmup: {WARMUP_STEPS}  missing_prob: {MISSING_PROBABILITY}")
    print()

    learned_model = load_hmm_model(LEARNED_MODEL_PATH)
    print(f"Loaded learned HMM model from {LEARNED_MODEL_PATH}")

    dqn_agents, double_dqn_agents = load_dqn_agents()
    print(f"Loaded DQN seeds: {list(dqn_agents)}")
    print(f"Loaded DoubleDQN seeds: {list(double_dqn_agents)}")
    print()

    all_results: dict[str, object] = {"config": {
        "eval_seeds": EVAL_SEEDS,
        "fleet_size": FLEET_SIZE,
        "arrival_horizon": ARRIVAL_HORIZON,
        "candidate_count": CANDIDATE_COUNT,
        "warmup_steps": WARMUP_STEPS,
        "missing_probability": MISSING_PROBABILITY,
        "assignment_risk_weight": RISK_WEIGHT,
        "planning_risk_weight": PLANNING_RISK_WEIGHT,
        "risk_wait_penalty": RISK_WAIT_PENALTY,
        "rolling_planner": "whca_star",
        "rolling_window": 5,
        "oracle_risk_policy_visible": False,
        "max_eval_steps": MAX_EVAL_STEPS,
        "learned_model": str(LEARNED_MODEL_PATH),
        "dqn_checkpoints": [
            str(D4_CHECKPOINT_DIR / f"dqn_seed{seed}.npz")
            for seed in D4_TRAIN_SEEDS
        ],
        "double_dqn_checkpoints": [
            str(D4_CHECKPOINT_DIR / f"double_dqn_seed{seed}.npz")
            for seed in D4_TRAIN_SEEDS
        ],
    }, "runs": []}

    for map_key, map_name in MAP_CONFIGS:
        map_path = DATA_DIR / f"{map_name}.map"
        warehouse = load_map(map_path)
        mapping_path = SEGMENT_MAPPING_DIR / f"segment_mapping_{map_name}.csv"
        mapping = read_segment_mapping(mapping_path)
        validate_aisle_segments(warehouse, mapping)
        robot_starts = load_robot_starts(map_name, FLEET_SIZE)

        print(f"--- Map: {map_name} ({warehouse.rows}x{warehouse.cols}, "
              f"{len(mapping)} mapped cells) ---")

        for load_label, arrival_rate in LOAD_CONFIGS.items():
            label = f"{map_key}_{load_label}"
            print(f"\n  Configuration: {label}  (lambda={arrival_rate})")

            # Train a fresh TabularQ for this config (light load only — fast)
            tabq = TabularQLearning(seed=10)
            env0 = TaskAssignmentEnvironment(
                warehouse, robot_starts, arrival_rate=arrival_rate,
                arrival_horizon=ARRIVAL_HORIZON, candidate_count=CANDIDATE_COUNT, seed=0,
            )
            print("  Training TabularQ (20 episodes, no risk)...")
            for ep in range(20):
                tabq.train_episode(env0, seed=4_000 + ep)

            policies = {
                "nearest_greedy": NearestRobotGreedy(),
                "risk_aware_greedy": RiskAwareGreedy(risk_weight=RISK_WEIGHT),
                "tabular_q": tabq,
                **dqn_agents,
                **double_dqn_agents,
            }

            all_rows: list[dict] = []

    # --- Condition 1: no risk ---
            print("  Evaluating: no_risk...")
            all_rows.extend(evaluate_condition(
                warehouse, robot_starts, arrival_rate,
                None,
                policies, "no_risk",
            ))

            # --- Condition 2: HMM risk (per-seed warm-up) ---
            print("  Evaluating: hmm_risk...")
            for seed in EVAL_SEEDS:
                risk_map, _ = warmup_risk_map(warehouse, mapping, learned_model, seed)
                # Capture risk_map in closure (not lambda default bug)
                def make_hmm_risk(rm: RiskMap):
                    return lambda pos: rm.risk(pos)
                hmm_risk_fn = make_hmm_risk(risk_map)

                per_seed_policies = {
                    k: v for k, v in policies.items()
                }
                for policy_name, policy in per_seed_policies.items():
                    env = TaskAssignmentEnvironment(
                        warehouse, robot_starts,
                        arrival_rate=arrival_rate,
                        arrival_horizon=ARRIVAL_HORIZON,
                        candidate_count=CANDIDATE_COUNT,
                        seed=seed,
                        risk_at=hmm_risk_fn,
                        planning_risk_at=hmm_risk_fn,
                        cache_static_risk_summary=True,
                        rolling_planner="whca_star",
                        rolling_window=5,
                        planning_risk_weight=PLANNING_RISK_WEIGHT,
                        planning_risk_wait_penalty=RISK_WAIT_PENALTY,
                    )
                    result = evaluate_policy_episode(
                        policy, env, seed=seed, max_steps=MAX_EVAL_STEPS
                    )
                    sojourn = result.mean_service_time
                    all_rows.append({
                        "condition": "hmm_risk",
                        "policy": policy_name,
                        "seed": seed,
                        "total_reward": round(result.total_reward, 4),
                        "steps": result.steps,
                        "tasks_assigned": result.tasks_assigned,
                        "tasks_completed": result.tasks_completed,
                        "tasks_remaining": result.tasks_remaining,
                        "planning_failures": result.planning_failures,
                        "throughput_per_tick": round(result.throughput_per_tick, 6),
                        "total_sojourn_time": round(result.total_sojourn_time, 4),
                        "mean_service_time": round(sojourn, 4) if sojourn is not None else None,
                        "truncated": result.truncated,
                        "hit_step_cap": result.steps >= MAX_EVAL_STEPS,
                    })

            # --- Condition 3: oracle risk (evaluation only) ---
            print("  Evaluating: oracle...")
            for seed in EVAL_SEEDS:
                estimated_risk_map, oracle_risk = warmup_risk_map(
                    warehouse, mapping, learned_model, seed
                )
                # Keep policy features on the learned M1 posterior. The true
                # hidden-state snapshot below is passed only to M3 planning.
                policy_risk_fn = lambda pos, rm=estimated_risk_map: rm.risk(pos)
                oracle_dict = oracle_risk

                def make_oracle_risk(od: dict):
                    return lambda pos: od.get(pos, 0.0)
                oracle_risk_fn = make_oracle_risk(oracle_dict)

                for policy_name, policy in policies.items():
                    env = TaskAssignmentEnvironment(
                        warehouse, robot_starts,
                        arrival_rate=arrival_rate,
                        arrival_horizon=ARRIVAL_HORIZON,
                        candidate_count=CANDIDATE_COUNT,
                        seed=seed,
                        risk_at=policy_risk_fn,
                        planning_risk_at=oracle_risk_fn,
                        cache_static_risk_summary=True,
                        rolling_planner="whca_star",
                        rolling_window=5,
                        planning_risk_weight=PLANNING_RISK_WEIGHT,
                        planning_risk_wait_penalty=RISK_WAIT_PENALTY,
                    )
                    result = evaluate_policy_episode(
                        policy, env, seed=seed, max_steps=MAX_EVAL_STEPS
                    )
                    sojourn = result.mean_service_time
                    all_rows.append({
                        "condition": "oracle",
                        "policy": policy_name,
                        "seed": seed,
                        "total_reward": round(result.total_reward, 4),
                        "steps": result.steps,
                        "tasks_assigned": result.tasks_assigned,
                        "tasks_completed": result.tasks_completed,
                        "tasks_remaining": result.tasks_remaining,
                        "planning_failures": result.planning_failures,
                        "throughput_per_tick": round(result.throughput_per_tick, 6),
                        "total_sojourn_time": round(result.total_sojourn_time, 4),
                        "mean_service_time": round(sojourn, 4) if sojourn is not None else None,
                        "truncated": result.truncated,
                        "hit_step_cap": result.steps >= MAX_EVAL_STEPS,
                    })

            # Save
            csv_path = OUTPUT_DIR / f"risk_condition_{label}.csv"
            with csv_path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=[
                    "condition", "policy", "seed", "total_reward", "steps",
                    "tasks_assigned", "tasks_completed", "tasks_remaining",
                    "planning_failures",
                    "throughput_per_tick", "total_sojourn_time",
                    "mean_service_time", "truncated", "hit_step_cap",
                ])
                writer.writeheader()
                writer.writerows(all_rows)
            print(f"  Saved: {csv_path}")

            # Print table
            print(f"\n  Three-condition comparison for {label}:")
            print_condition_table(all_rows, policies)

            # Compare the explicitly risk-aware assignment policy; nearest
            # greedy is insensitive to risk features, so its old "oracle
            # benefit" fraction was not a meaningful summary statistic.
            risk_aware_rewards = {
                condition: mean(
                    row["total_reward"] for row in all_rows
                    if row["condition"] == condition
                    and row["policy"] == "risk_aware_greedy"
                )
                for condition in ("no_risk", "hmm_risk", "oracle")
            }
            print("\n  RiskAwareGreedy mean reward by condition: "
                  + ", ".join(
                      f"{name}={value:.1f}"
                      for name, value in risk_aware_rewards.items()
                  ))

            all_results["runs"].append({  # type: ignore[union-attr]
                "label": label,
                "map": map_name,
                "arrival_rate": arrival_rate,
                "risk_aware_greedy_mean_reward_by_condition": {
                    name: round(value, 4)
                    for name, value in risk_aware_rewards.items()
                },
            })

    summary_path = OUTPUT_DIR / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nSummary saved: {summary_path}")
    print("D6 complete.")


if __name__ == "__main__":
    main()
