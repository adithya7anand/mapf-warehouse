"""Decision diagnostics for M2 policies: what each decision offered and how it was made.

``python -m mapf_warehouse.experiments.m2_diagnostics`` replays a frozen list of
evaluation cases (by default the E5 grid, all three maps) exactly as the batch
runner ran them and records, for every episode:

- how many decisions were real choices (two or more candidate robots);
- forced waits (tasks queued, no idle robot) and voluntary waits (Wait chosen
  although a robot was available), and ticks with no idle robot at all;
- agreement with nearest and risk-aware greedy on the same decision;
- the gap between the two best candidate scores, divided by the best |Q|;
- for tabular Q, how each real choice was decided (learned values compared,
  an unvisited entry picked, or a tie-break among unvisited entries);
- the extra pickup distance versus the nearest candidate;
- robot utilisation, and decisions where a busy robot could reach the pickup
  sooner than greedy's chosen idle robot (room for a useful Wait).

Each replay is checked against the frozen ``episodes.csv`` (total reward and
completed tasks must match). Replays never learn or explore; extra context is
read from static distances only, so the replayed decisions are the frozen ones.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from mapf_warehouse.assignment.baselines import NearestRobotGreedy, RiskAwareGreedy
from mapf_warehouse.assignment.q_learning import TabularQLearning
from mapf_warehouse.assignment.state import AssignAction, WaitAction
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import build_environment, build_policy
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    provenance,
    write_csv,
)
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline

DEFINITIONS = {
    "ticks": "simulated ticks replayed (700 for every E5 case)",
    "ticks_no_idle_robot": "ticks whose decision found no idle robot (busy fleet)",
    "ticks_empty_queue": "ticks with no queued task (Wait is the only action, nothing to do)",
    "forced_waits": "ticks with a queued task but no idle candidate robot (Wait is forced)",
    "assignable_decisions": "ticks with a queued task and at least one candidate robot",
    "real_choices": "assignable decisions with two or more candidate robots",
    "voluntary_waits": "assignable decisions where the policy chose Wait",
    "agree_nearest": "assignable decisions where the policy chose nearest greedy's action",
    "agree_risk_aware": "assignable decisions where the policy chose risk-aware greedy's action",
    "q_gap_rel": "real choices: (best - second-best candidate score) / |best score|; "
                 "learned policies only; reported as the episode median and mean",
    "tabular_learned_comparison": "tabular real choices whose chosen action and at least one "
                                  "other valid action have learned table entries",
    "tabular_chose_unvisited": "tabular real choices where an unvisited action (default value) won",
    "tabular_all_unvisited": "tabular real choices with no learned entry (first-action tie-break)",
    "tabular_full_coverage": "tabular real choices where every valid action has a learned entry",
    "tabular_any_coverage": "tabular real choices where any valid action has a learned entry "
                            "(the weak definition behind E5's saved table_coverage)",
    "extra_pickup_distance": "sum over assignments of chosen pickup distance minus the nearest "
                             "candidate's distance (cells)",
    "assignments_extra_ge4": "assignments whose robot was 4 or more cells farther than the nearest",
    "busy_sooner": "assignable decisions where some busy robot's static ETA to the pickup "
                   "(cells left on its task + cells from its delivery to the pickup) is "
                   "below risk-aware greedy's chosen pickup distance",
    "utilisation_measurement": "busy robot-ticks / (fleet size x measured ticks), ticks 101-700",
}

COUNTERS = (
    "ticks", "ticks_no_idle_robot", "ticks_empty_queue", "forced_waits",
    "assignable_decisions", "real_choices", "voluntary_waits", "voluntary_waits_real_choice",
    "assignments", "agree_nearest", "agree_risk_aware", "agree_nearest_real_choice",
    "agree_risk_aware_real_choice", "extra_pickup_distance", "assignments_extra_gt0",
    "assignments_extra_ge4", "busy_sooner", "busy_sooner_real_choice",
    "tabular_learned_comparison", "tabular_chose_unvisited", "tabular_all_unvisited",
    "tabular_only_chosen_visited", "tabular_full_coverage", "tabular_any_coverage",
    "learned_decided", "q_gap_decisions",
)


def _token(action) -> str:
    return "wait" if isinstance(action, WaitAction) else f"assign:{action.robot_id}"


def _scores(policy, context) -> dict[str, float] | None:
    """Policy scores per valid action, or ``None`` for rules without scores."""
    if isinstance(policy, TabularQLearning):
        return {_token(a): policy._value(context, a) for a in context.valid_actions}
    if hasattr(policy, "action_values"):
        return {str(k): float(v) for k, v in policy.action_values(context).items()}
    return None


def _tabular_category(policy: TabularQLearning, context, action) -> dict[str, int]:
    state = policy._state_key(context)
    visited = {_token(a): (state, policy._action_key(context, a)) in policy.q_values
               for a in context.valid_actions}
    chosen = visited[_token(action)]
    others = sum(v for k, v in visited.items() if k != _token(action))
    return {
        "tabular_any_coverage": int(any(visited.values())),
        "tabular_full_coverage": int(all(visited.values())),
        "tabular_all_unvisited": int(not any(visited.values())),
        "tabular_chose_unvisited": int(not chosen and any(visited.values())),
        "tabular_learned_comparison": int(chosen and others > 0),
        "tabular_only_chosen_visited": int(chosen and others == 0),
    }


def diagnose_case(config: EpisodeConfig, root: Path = ROOT, *,
                  episode_timeout: float | None = None) -> dict:
    """Replay one frozen case exactly and return its decision statistics.

    ``episode_timeout`` replaces the case's wall-clock guard (the replay itself is
    deterministic, so a longer guard only avoids timeouts on a busy machine); the
    case identity is unchanged.
    """
    started = perf_counter()
    counts = dict.fromkeys(COUNTERS, 0)
    gaps: list[float] = []
    total_reward = 0.0
    completed = 0
    busy_robot_ticks = 0
    measured_ticks = 0
    status, error = "horizon_reached", None
    try:
        limit = config.episode_timeout_seconds if episode_timeout is None else episode_timeout
        with deadline(limit, "episode_timeout"):
            environment, _simulation, _ = build_environment(config, root)
            environment.rich_context = True
            policy = build_policy(config, root)
            nearest = NearestRobotGreedy()
            risk_aware = RiskAwareGreedy(config.policy_risk_weight)
            fleet = len(environment.robot_starts)
            end = config.arrival_horizon + config.drain_steps
            for _ in range(min(end, config.max_steps)):
                context = environment.decision_context()
                action = policy.select_action(context, explore=False)
                observation = context.observation
                counts["ticks"] += 1
                if not any(robot.idle for robot in observation.robots):
                    counts["ticks_no_idle_robot"] += 1
                candidates = context.candidates
                if not observation.pending_tasks:
                    counts["ticks_empty_queue"] += 1
                elif not candidates:
                    counts["forced_waits"] += 1
                else:
                    real = len(candidates) >= 2
                    counts["assignable_decisions"] += 1
                    counts["real_choices"] += real
                    nearest_action = nearest.select_action(context)
                    risk_action = risk_aware.select_action(context)
                    counts["agree_nearest"] += action == nearest_action
                    counts["agree_risk_aware"] += action == risk_action
                    if real:
                        counts["agree_nearest_real_choice"] += action == nearest_action
                        counts["agree_risk_aware_real_choice"] += action == risk_action
                    distances = {c.robot_id: c.pickup_path_distance for c in candidates}
                    nearest_distance = min(distances.values())
                    if isinstance(action, WaitAction):
                        counts["voluntary_waits"] += 1
                        counts["voluntary_waits_real_choice"] += real
                    else:
                        extra = distances[action.robot_id] - nearest_distance
                        counts["assignments"] += 1
                        counts["extra_pickup_distance"] += extra
                        counts["assignments_extra_gt0"] += extra > 0
                        counts["assignments_extra_ge4"] += extra >= 4
                    if isinstance(risk_action, AssignAction) and context.extras is not None:
                        greedy_distance = distances[risk_action.robot_id]
                        sooner = any(b.pickup_eta < greedy_distance
                                     for b in context.extras.busy_robots)
                        counts["busy_sooner"] += sooner
                        counts["busy_sooner_real_choice"] += sooner and real
                    if real:
                        scores = _scores(policy, context)
                        if scores is not None:
                            ranked = sorted((scores[_token(AssignAction(c.robot_id))]
                                             for c in candidates), reverse=True)
                            if abs(ranked[0]) > 1e-12:
                                gaps.append((ranked[0] - ranked[1]) / abs(ranked[0]))
                                counts["q_gap_decisions"] += 1
                        if isinstance(policy, TabularQLearning):
                            for key, value in _tabular_category(policy, context, action).items():
                                counts[key] += value
                        elif hasattr(policy, "decided_by_learning"):
                            counts["learned_decided"] += bool(policy.decided_by_learning(context))
                transition = environment.step(action)
                total_reward += transition.reward
                completed += len(transition.info["completed_task_ids"])
                tick = transition.observation.tick
                if config.warmup_steps < tick <= config.arrival_horizon:
                    measured_ticks += 1
                    busy_robot_ticks += sum(not r.idle for r in transition.observation.robots)
                if transition.done:
                    status = "complete"
                    break
    except DeadlineExceeded as exc:
        status, error = exc.kind, str(exc)
    row = {
        "case_id": fingerprint(config.to_dict())[:16], "status": status, "error": error,
        "map_name": config.map_name, "arrival_rate": config.arrival_rate,
        "policy": config.policy, "policy_checkpoint": config.policy_checkpoint,
        "training_seed": _training_seed(config.policy_checkpoint),
        "seed": config.seed, "condition": config.condition,
        **counts,
        "total_reward": total_reward, "tasks_completed": completed,
        "ticks_no_idle_fraction": counts["ticks_no_idle_robot"] / counts["ticks"]
        if counts["ticks"] else None,
        "utilisation_measurement": busy_robot_ticks / (fleet * measured_ticks)
        if measured_ticks else None,
        "mean_extra_pickup_distance": counts["extra_pickup_distance"] / counts["assignments"]
        if counts["assignments"] else None,
        "q_gap_rel_median": statistics.median(gaps) if gaps else None,
        "q_gap_rel_mean": statistics.fmean(gaps) if gaps else None,
        "wall_seconds": perf_counter() - started,
    }
    return row


def _training_seed(checkpoint: str | None) -> int | None:
    """Training seed from a ``runs/<learner>-<seed>/`` checkpoint path, if present."""
    if not checkpoint:
        return None
    for part in Path(checkpoint).parts:
        name, _, seed = part.rpartition("-")
        if name and seed.isdigit():
            return int(seed)
    return None


def _worker(config_data: dict, root: str, episode_timeout: float | None = None) -> dict:
    return diagnose_case(EpisodeConfig(**config_data), Path(root),
                         episode_timeout=episode_timeout)


def check_against_frozen(rows: list[dict], frozen_csv: Path) -> int:
    """Mark each row's ``replay_matches``; return how many rows match."""
    with frozen_csv.open(newline="") as stream:
        frozen = {row["case_id"]: row for row in csv.DictReader(stream)}
    matches = 0
    for row in rows:
        reference = frozen.get(row["case_id"])
        ok = (reference is not None and row["status"] in ("complete", "horizon_reached")
              and abs(float(reference["total_reward"]) - row["total_reward"]) < 1e-9
              and int(reference["tasks_completed"]) == row["tasks_completed"])
        row["frozen_total_reward"] = float(reference["total_reward"]) if reference else None
        row["replay_matches"] = ok
        matches += ok
    return matches


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarize(rows: Iterable[dict]) -> list[dict]:
    """One row per map x load x policy: per-episode means and pooled rates."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["status"] in ("complete", "horizon_reached"):
            groups[(row["map_name"], float(row["arrival_rate"]), row["policy"])].append(row)
    summary = []
    for (map_name, rate, policy), members in sorted(groups.items()):
        def total(key, members=members):
            return sum(float(m[key]) for m in members)

        def mean(key, members=members):
            values = [float(m[key]) for m in members if m[key] not in (None, "")]
            return statistics.fmean(values) if values else None

        summary.append({
            "map_name": map_name, "arrival_rate": rate, "policy": policy,
            "episodes": len(members),
            "seeds": len({m["seed"] for m in members}),
            "training_seeds": len({m["training_seed"] for m in members
                                   if m["training_seed"] is not None}),
            "mean_real_choices_per_episode": mean("real_choices"),
            "mean_assignable_decisions_per_episode": mean("assignable_decisions"),
            "mean_forced_waits_per_episode": mean("forced_waits"),
            "mean_voluntary_waits_per_episode": mean("voluntary_waits"),
            "mean_ticks_no_idle_fraction": mean("ticks_no_idle_fraction"),
            "voluntary_wait_rate": _ratio(total("voluntary_waits"), total("assignable_decisions")),
            "agreement_nearest": _ratio(total("agree_nearest"), total("assignable_decisions")),
            "agreement_risk_aware": _ratio(total("agree_risk_aware"),
                                           total("assignable_decisions")),
            "agreement_nearest_real_choice": _ratio(total("agree_nearest_real_choice"),
                                                    total("real_choices")),
            "agreement_risk_aware_real_choice": _ratio(total("agree_risk_aware_real_choice"),
                                                       total("real_choices")),
            "mean_q_gap_rel_median": mean("q_gap_rel_median"),
            "mean_q_gap_rel_mean": mean("q_gap_rel_mean"),
            "tabular_learned_comparison_rate": _ratio(total("tabular_learned_comparison"),
                                                      total("real_choices"))
            if policy == "tabular" else None,
            "tabular_chose_unvisited_rate": _ratio(total("tabular_chose_unvisited"),
                                                   total("real_choices"))
            if policy == "tabular" else None,
            "tabular_all_unvisited_rate": _ratio(total("tabular_all_unvisited"),
                                                 total("real_choices"))
            if policy == "tabular" else None,
            "tabular_full_coverage_rate": _ratio(total("tabular_full_coverage"),
                                                 total("real_choices"))
            if policy == "tabular" else None,
            "tabular_any_coverage_rate": _ratio(total("tabular_any_coverage"),
                                                total("real_choices"))
            if policy == "tabular" else None,
            "mean_extra_pickup_distance_per_assignment": _ratio(total("extra_pickup_distance"),
                                                                total("assignments")),
            "assignments_extra_ge4_rate": _ratio(total("assignments_extra_ge4"),
                                                 total("assignments")),
            "busy_sooner_rate": _ratio(total("busy_sooner"), total("assignable_decisions")),
            "mean_utilisation_measurement": mean("utilisation_measurement"),
            "replay_matches": sum(bool(m.get("replay_matches")) for m in members),
        })
    return summary


def run_diagnostics(config_path: Path, output: Path, *, frozen: Path | None = None,
                    workers: int = 1, root: Path = ROOT,
                    maps: tuple[str, ...] | None = None,
                    episode_timeout: float | None = None) -> dict:
    """Replay every case (optionally only some maps) and write CSVs and a manifest."""
    cases = [EpisodeConfig(**row) for row in json.loads(config_path.read_text())]
    if maps:
        cases = [case for case in cases if case.map_name in maps]
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    rows: dict[str, dict] = {}
    order = [fingerprint(case.to_dict())[:16] for case in cases]
    if workers <= 1:
        for case, case_id in zip(cases, order, strict=True):
            rows[case_id] = diagnose_case(case, root, episode_timeout=episode_timeout)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_worker, case.to_dict(), str(root), episode_timeout): case_id
                       for case, case_id in zip(cases, order, strict=True)}
            for done, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows[futures[future]] = row
                print(f"[{done}/{len(cases)}] {row['map_name']} {row['arrival_rate']} "
                      f"{row['policy']} seed {row['seed']}: {row['status']} "
                      f"({row['wall_seconds']:.1f}s)", flush=True)
    ordered = [rows[case_id] for case_id in order]
    matches = check_against_frozen(ordered, frozen) if frozen else None
    write_csv(output / "episodes.csv", ordered)
    write_csv(output / "summary.csv", summarize(ordered))
    manifest = {
        "schema_version": 1,
        "description": "M2 decision diagnostics: exact replays of frozen evaluation cases",
        "config": str(config_path.resolve().relative_to(root.resolve()))
        if config_path.resolve().is_relative_to(root.resolve()) else str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "frozen_episodes": str(frozen.resolve().relative_to(root.resolve()))
        if frozen and frozen.resolve().is_relative_to(root.resolve()) else
        (str(frozen) if frozen else None),
        "maps": sorted({case.map_name for case in cases}),
        "cases": len(cases),
        "status_counts": dict(sorted(
            {s: sum(r["status"] == s for r in ordered) for s in {r["status"] for r in ordered}}
            .items())),
        "replay_matches": matches,
        "workers": workers,
        "episode_timeout_override_seconds": episode_timeout,
        "wall_seconds": perf_counter() - started,
        "definitions": DEFINITIONS,
        "provenance": provenance(cases, root),
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path,
                        default=ROOT / "configs/experiments/m2_e5_evaluation.json")
    parser.add_argument("--frozen", type=Path,
                        default=ROOT / "results/paper/m2/e5-v1/episodes.csv",
                        help="frozen episodes.csv to check replays against ('' to skip)")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/paper/m2/diagnostics-v1")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--maps", nargs="*", help="only these map names")
    parser.add_argument("--episode-timeout", type=float, default=None,
                        help="wall-clock guard per replay in seconds (default: each case's own)")
    args = parser.parse_args()
    frozen = args.frozen if args.frozen and str(args.frozen) else None
    manifest = run_diagnostics(args.config, args.output, frozen=frozen, workers=args.workers,
                               maps=tuple(args.maps) if args.maps else None,
                               episode_timeout=args.episode_timeout)
    print(json.dumps({k: manifest[k] for k in ("cases", "status_counts", "replay_matches",
                                                "wall_seconds")}, indent=2))
    if manifest["replay_matches"] is not None and manifest["replay_matches"] != manifest["cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
