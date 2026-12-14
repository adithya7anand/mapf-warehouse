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

from mapf_warehouse.experiments.config import ROOT, EpisodeConfig

# The counters live in ``decisions`` (drop-15) so that live E5b episodes record
# exactly what these replays record; the names stay importable from here.
from mapf_warehouse.experiments.decisions import (  # noqa: F401
    COUNTERS,
    DEFINITIONS,
    DecisionRecorder,
)
from mapf_warehouse.experiments.decisions import action_token as _token  # noqa: F401
from mapf_warehouse.experiments.decisions import policy_scores as _scores  # noqa: F401
from mapf_warehouse.experiments.decisions import (  # noqa: F401
    tabular_category as _tabular_category,
)
from mapf_warehouse.experiments.runner import build_environment, build_policy
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    provenance,
    write_csv,
)
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline


def diagnose_case(config: EpisodeConfig, root: Path = ROOT, *,
                  episode_timeout: float | None = None) -> dict:
    """Replay one frozen case exactly and return its decision statistics.

    ``episode_timeout`` replaces the case's wall-clock guard (the replay itself is
    deterministic, so a longer guard only avoids timeouts on a busy machine); the
    case identity is unchanged.
    """
    started = perf_counter()
    recorder = None
    status, error = "horizon_reached", None
    try:
        limit = config.episode_timeout_seconds if episode_timeout is None else episode_timeout
        with deadline(limit, "episode_timeout"):
            environment, _simulation, _ = build_environment(config, root)
            environment.rich_context = True
            policy = build_policy(config, root)
            recorder = DecisionRecorder(config, policy, len(environment.robot_starts))
            end = config.arrival_horizon + config.drain_steps
            for _ in range(min(end, config.max_steps)):
                context = environment.decision_context()
                action = policy.select_action(context, explore=False)
                recorder.observe(context, action)
                transition = environment.step(action)
                recorder.after_step(transition)
                if transition.done:
                    status = "complete"
                    break
    except DeadlineExceeded as exc:
        status, error = exc.kind, str(exc)
    if recorder is None:
        recorder = DecisionRecorder(config, None, config.fleet_size)
    row = {
        "case_id": fingerprint(config.to_dict())[:16], "status": status, "error": error,
        "map_name": config.map_name, "arrival_rate": config.arrival_rate,
        "policy": config.policy, "policy_checkpoint": config.policy_checkpoint,
        "training_seed": _training_seed(config.policy_checkpoint),
        "seed": config.seed, "condition": config.condition,
        **recorder.row(),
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
