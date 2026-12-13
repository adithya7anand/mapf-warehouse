"""Measured headroom over risk-aware greedy (drop-14 diagnosis), small map.

``python -m mapf_warehouse.experiments.m2_headroom`` runs exploration-free
episodes on the protocol's fresh validation seeds
(``post_hoc_seed_splits.validation``) at the light, near-capacity and heavy
small-map loads, for:

- risk-aware greedy with other risk weights (the protocol uses 5);
- a busy-robot Wait rule: risk-aware greedy, except that it waits (held until
  the next event, as the v2 learners do) while a busy robot would reach the
  oldest task's pickup sooner than greedy's chosen idle robot, by static
  shortest paths. The rule reads only dispatcher-side information; it is a
  diagnostic reference, not a proposed method.

``--noise`` also measures how separable single decisions are. At sampled
greedy decisions it scores every alternative action against greedy's choice
with ``H``-tick rollouts from copies of the simulator under several resampled
futures (common random numbers within a future: the same arrivals, movement
delays and congestion draws for both actions), and reports the mean
difference (signal) and its standard deviation across futures (noise). The
copies are a measuring device only: no policy reads them.
"""

import argparse
import copy
import json
import os
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from mapf_warehouse.assignment.baselines import RiskAwareGreedy
from mapf_warehouse.assignment.semi_mdp import WaitHold, is_decision
from mapf_warehouse.assignment.state import (
    AssignmentAction,
    AssignmentDecisionContext,
    WaitAction,
)
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m2_config import M2Config
from mapf_warehouse.experiments.m2_pilot import near_capacity_rate, paired_bootstrap
from mapf_warehouse.experiments.m2_train import rollout
from mapf_warehouse.experiments.runner import build_environment
from mapf_warehouse.experiments.storage import atomic_json, provenance, write_csv

OUTPUT = ROOT / "results/paper/m2/headroom-v1"
REFERENCE = "risk_aware_5"
RISK_WEIGHTS = (0.0, 2.5, 5.0, 10.0, 20.0)
LIGHT, HEAVY = 0.08, 0.22
NOISE = {"seeds": 3, "loads": (LIGHT, HEAVY), "start_tick": 100, "end_tick": 600,
         "every": 12, "horizon": 100, "discount": 0.99, "futures": 6}


class BusyRobotWaitRule:
    """Risk-aware greedy that waits while a busy robot would reach the pickup sooner."""

    def __init__(self, risk_weight: float = 5.0, max_hold: int = 5) -> None:
        self.greedy = RiskAwareGreedy(risk_weight)
        self.hold = WaitHold(max_hold)

    def select_action(self, context: AssignmentDecisionContext, *,
                      explore: bool = False) -> AssignmentAction:
        del explore
        if self.hold.active(context):
            return WaitAction()
        action = self.greedy.select_action(context)
        if is_decision(context) and context.extras is None:
            raise ValueError("the busy-robot rule needs a rich decision context")
        if is_decision(context) and context.extras.busy_robots:
            chosen = next(c for c in context.candidates if c.robot_id == action.robot_id)
            eta = min(robot.pickup_eta for robot in context.extras.busy_robots)
            if eta < chosen.pickup_path_distance:
                action = WaitAction()
        self.hold.update(context, action)
        return action


def policies() -> dict[str, object]:
    named: dict[str, object] = {f"risk_aware_{w:g}": RiskAwareGreedy(w) for w in RISK_WEIGHTS}
    named["busy_robot_wait"] = BusyRobotWaitRule()
    return named


def _episode(job: tuple[str, float, int]) -> dict:
    name, rate, seed = job
    config = M2Config()
    environment = build_environment(config.episode_config("small", rate, seed))[0]
    environment.rich_context = True
    stats = rollout(policies()[name], environment, seed, config.horizon)
    return {"policy": name, "arrival_rate": rate, "seed": seed, "total_reward": stats["reward"],
            "tasks_completed": stats["completed"], "assignable": stats["assignable"],
            "waits_when_assignable": stats["waits_when_assignable"],
            "final_backlog": stats["final_backlog"]}


def summarize(rows: list[dict]) -> list[dict]:
    """Paired differences from risk-aware greedy (weight 5) per load and policy."""
    reference = {(r["arrival_rate"], r["seed"]): r["total_reward"]
                 for r in rows if r["policy"] == REFERENCE}
    groups: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["arrival_rate"], row["policy"])].append(row)
    summary = []
    for (rate, name), members in sorted(groups.items()):
        differences = [r["total_reward"] - reference[(rate, r["seed"])] for r in members]
        low, high = paired_bootstrap(differences)
        assignable = sum(r["assignable"] for r in members)
        summary.append({
            "arrival_rate": rate, "policy": name, "episodes": len(members),
            "mean_total_reward": statistics.fmean(r["total_reward"] for r in members),
            "mean_tasks_completed": statistics.fmean(r["tasks_completed"] for r in members),
            "wait_rate_when_assignable":
                sum(r["waits_when_assignable"] for r in members) / assignable if assignable else 0.0,
            "mean_difference": statistics.fmean(differences), "ci95_low": low, "ci95_high": high,
            "wins": sum(d > 0 for d in differences), "ties": sum(d == 0 for d in differences),
            "losses": sum(d < 0 for d in differences),
        })
    return summary


def _reseed(environment, future: int) -> None:
    """Resample everything after now that does not depend on the decisions."""
    environment._generator._rng = np.random.default_rng(future)
    environment._movement_random.seed(future + 1)
    congestion = environment.simulation.congestion_generator
    congestion._state_random.seed(future + 2)
    congestion._emission_random.seed(future + 3)
    congestion._dropout_random.seed(future + 4)


def rollout_return(environment, first: AssignmentAction, *, horizon: int, discount: float,
                   future: int) -> float:
    """``sum_{k<H} gamma**k r`` after ``first`` and then greedy, in a reseeded copy."""
    greedy = RiskAwareGreedy(5.0)
    clone = copy.deepcopy(environment)
    clone.rich_context = False
    _reseed(clone, future)
    hold = WaitHold(5)
    hold.update(clone.decision_context(), first)
    total = clone.step(first).reward
    weight = 1.0
    for _ in range(horizon - 1):
        weight *= discount
        context = clone.decision_context()
        if hold.active(context):
            action = WaitAction()
        else:
            action = greedy.select_action(context)
            hold.update(context, action)
        total += weight * clone.step(action).reward
    return total


def _noise_case(job: tuple[float, int]) -> list[dict]:
    rate, seed = job
    config = M2Config()
    environment = build_environment(config.episode_config("small", rate, seed))[0]
    environment.rich_context = True
    environment.reset(seed=seed)
    greedy = RiskAwareGreedy(5.0)
    rows = []
    for tick in range(NOISE["end_tick"]):
        context = environment.decision_context()
        if tick >= NOISE["start_tick"] and tick % NOISE["every"] == 0 and is_decision(context):
            chosen = greedy.select_action(context)
            candidate = next(c for c in context.candidates if c.robot_id == chosen.robot_id)
            busy = context.extras.busy_robots
            sooner = bool(busy) and min(r.pickup_eta for r in busy) < candidate.pickup_path_distance
            for action in context.valid_actions:
                if action == chosen:
                    continue
                differences = []
                for k in range(NOISE["futures"]):
                    future = int(1_000_003 * (k + 1) + 7919 * seed + tick)
                    args = {"horizon": NOISE["horizon"], "discount": NOISE["discount"],
                            "future": future}
                    differences.append(rollout_return(environment, action, **args)
                                       - rollout_return(environment, chosen, **args))
                rows.append({"arrival_rate": rate, "seed": seed, "tick": tick,
                             "action": "wait" if isinstance(action, WaitAction) else "robot",
                             "busy_robot_sooner": sooner,
                             "mean_difference": statistics.fmean(differences),
                             "sd_difference": statistics.pstdev(differences)})
        environment.step(greedy.select_action(context))
    return rows


def summarize_noise(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["arrival_rate"], row["action"], row["busy_robot_sooner"])].append(row)
    return [{
        "arrival_rate": rate, "action": action, "busy_robot_sooner": sooner,
        "decisions": len(members),
        "mean_signal": statistics.fmean(r["mean_difference"] for r in members),
        "share_better_than_greedy": sum(r["mean_difference"] > 0 for r in members) / len(members),
        "mean_noise_sd": statistics.fmean(r["sd_difference"] for r in members),
    } for (rate, action, sooner), members in sorted(groups.items())]


def run_headroom(output: Path = OUTPUT, *, loads: tuple[float, ...], workers: int = 1,
                 noise: bool = False, root: Path = ROOT) -> tuple[dict, list[dict]]:
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    seeds = tuple(protocol["post_hoc_seed_splits"]["validation"])
    started = perf_counter()
    jobs = [(name, rate, seed) for name in policies() for rate in loads for seed in seeds]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(_episode, jobs))
        noise_rows = ([row for part in pool.map(_noise_case, [
            (rate, seed) for rate in NOISE["loads"] for seed in seeds[:NOISE["seeds"]]])
            for row in part] if noise else [])
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    write_csv(output / "episodes.csv", rows)
    write_csv(output / "summary.csv", summary)
    if noise:
        write_csv(output / "target_noise.csv", noise_rows)
        write_csv(output / "target_noise_summary.csv", summarize_noise(noise_rows))
    config = M2Config()
    manifest = {
        "schema_version": 1,
        "description": "Headroom over risk-aware greedy: risk weights and a busy-robot "
                       "Wait rule on fresh validation seeds; optional one-step target noise",
        "seeds": list(seeds), "loads": list(loads), "risk_weights": list(RISK_WEIGHTS),
        "reference": REFERENCE, "noise": NOISE if noise else None,
        "episodes": len(rows), "workers": workers, "wall_seconds": perf_counter() - started,
        "provenance": provenance([config.episode_config("small", loads[0], seeds[0])], root),
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--selection", type=Path,
                        default=ROOT / "results/paper/m2/capacity-pilot-v2/selection.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--noise", action="store_true", help="also measure target noise")
    args = parser.parse_args()
    loads = (LIGHT, near_capacity_rate(args.selection), HEAVY)
    manifest, summary = run_headroom(args.output, loads=loads, workers=args.workers,
                                     noise=args.noise)
    print(json.dumps({k: manifest[k] for k in ("episodes", "loads", "wall_seconds")}))
    for row in summary:
        print(f"{row['arrival_rate']:.3f} {row['policy']:18s} diff={row['mean_difference']:+8.1f} "
              f"CI=[{row['ci95_low']:+.1f}, {row['ci95_high']:+.1f}] "
              f"W/T/L={row['wins']}/{row['ties']}/{row['losses']} "
              f"wait={row['wait_rate_when_assignable']:.3f}")


if __name__ == "__main__":
    main()
