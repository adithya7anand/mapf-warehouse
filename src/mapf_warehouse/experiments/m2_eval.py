"""E5 held-out evaluation: frozen checkpoints versus both greedy baselines.

``evaluation_configs`` turns a finished training stage into the exact episode
list to commit under ``configs/experiments``. ``run_evaluation`` runs it through
the shared batch runner, whose final mode requires committed source, configs and
checkpoints plus reserved evaluation seeds. Decision diagnostics then replay the
small-map held-out cases to compare each learned choice with nearest-greedy.
"""

import json
import logging
from pathlib import Path
from time import perf_counter

from mapf_warehouse.assignment.baselines import NearestRobotGreedy
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import BASELINES, M2Config
from mapf_warehouse.experiments.m2_train import rollout
from mapf_warehouse.experiments.runner import build_environment, build_policy
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    run_batch,
    write_csv,
)
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline


def trained_policies(training_manifest: dict) -> tuple[list[dict], list[dict]]:
    """Selected checkpoints per run, plus runs that produced none (kept as gaps)."""
    available, missing = [], []
    for run in training_manifest["runs"]:
        row = {"learner": run["learner"], "algorithm": run["algorithm"],
               "training_seed": run["training_seed"], "status": run["status"]}
        if run.get("selected_checkpoint"):
            available.append({**row, "checkpoint": run["selected_checkpoint"],
                              "hidden_size": run.get("hidden_size", 32)})
        else:
            missing.append(row)
    return available, missing


def evaluation_configs(config: M2Config, training_manifest: dict) -> list[EpisodeConfig]:
    """Small-map loads plus proposal-map transfer, every policy on every held-out seed."""
    if training_manifest["config"] != config.to_dict():
        raise ValueError("training manifest was produced by a different M2 configuration")
    expected = {(s["name"], seed) for s in config.learners for seed in config.training_seeds}
    actual = [(r["learner"], r["training_seed"]) for r in training_manifest["runs"]]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("training manifest must retain every planned learner/seed run")
    available, missing = trained_policies(training_manifest)
    if missing:
        raise ValueError(f"cannot freeze evaluation with missing training checkpoints: {missing}")
    policies = [{"policy": name} for name in BASELINES] + [
        {"policy": run["algorithm"], "policy_checkpoint": run["checkpoint"],
         "policy_hidden_size": run["hidden_size"]} for run in available
    ]
    settings = [("small", config.loads)] + [(name, config.transfer_loads)
                                           for name in config.transfer_maps]
    return [config.episode_config(map_name, rate, seed, **policy)
            for map_name, loads in settings for _load, rate in loads
            for seed in config.evaluation_seeds for policy in policies]


def write_evaluation_config(config: M2Config, training_output: Path, destination: Path) -> int:
    manifest = json.loads((training_output / "manifest.json").read_text())
    cases = [case.to_dict() for case in evaluation_configs(config, manifest)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(cases, indent=2) + "\n")
    return len(cases)


def decision_diagnostics(cases: list[EpisodeConfig], root: Path = ROOT, *,
                         budget_seconds: float = 300, output: Path | None = None,
                         existing: list[dict] | None = None,
                         completed_ids: set[str] | None = None) -> list[dict]:
    """Bounded, journalled small-map replays; terminal outcomes are never retried."""
    rows = list(existing or [])
    for row in rows:
        if row["status"] == "running":
            row["status"] = "interrupted"
    previous = {r["case_id"] for r in rows}
    reference = NearestRobotGreedy()
    for case in cases:
        if case.map_name != "small" or case.policy in BASELINES:
            continue
        case_id = fingerprint(case.to_dict())[:16]
        if case_id in previous:
            continue
        row = {
            "case_id": case_id, "status": "running", "wall_seconds": 0.0,
            "policy": case.policy, "checkpoint": case.policy_checkpoint,
            "arrival_rate": case.arrival_rate, "evaluation_seed": case.seed,
        }
        remaining = budget_seconds - sum(r["wall_seconds"] for r in rows)
        rows.append(row)
        if completed_ids is not None and case_id not in completed_ids:
            row["status"] = "evaluation_incomplete"
        elif remaining <= 0:
            row["status"] = "not_run_budget"
        else:
            limit = min(case.episode_timeout_seconds, remaining)
            # Charge an unknown interrupted replay conservatively on resume.
            row["wall_seconds"] = limit
            if output:
                atomic_json(output, rows)
            started = perf_counter()
            try:
                with deadline(limit, "diagnostic_timeout"):
                    environment, _, _ = build_environment(case, root)
                    policy = build_policy(case, root)
                    stats = rollout(policy, environment, case.seed, case.arrival_horizon,
                                    reference=reference)
                assignable = stats["assignable"]
                row.update({"status": "complete", **stats,
                            "wait_rate_when_assignable": stats["waits_when_assignable"] / assignable
                            if assignable else None,
                            "agreement_with_nearest": stats["agree"] / assignable if assignable else None,
                            "table_coverage": stats["table_covered"] / assignable
                            if assignable and case.policy == "tabular" else None})
            except DeadlineExceeded:
                row["status"] = "diagnostic_timeout"
            except Exception as exc:
                logging.getLogger(__name__).exception("M2 diagnostic %s failed", case_id)
                row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            row["wall_seconds"] = perf_counter() - started
        if output:
            atomic_json(output, rows)
    return rows


def run_evaluation(cases: list[EpisodeConfig], output: Path, *, purpose: str = "pilot",
                   budget_seconds: float = 5400, resume: bool = False,
                   root: Path = ROOT, workers: int = 1) -> dict:
    output = output.resolve()
    if resume and (output / "manifest.json").exists():
        old = json.loads((output / "manifest.json").read_text())
        for case in old["cases"]:
            if (case["status"] not in ("pending", "running", "interrupted", "not_run_budget")
                    and case["attempts"]
                    and not (output / case["attempts"][-1]["directory"] / "result.json").exists()):
                raise ValueError("resume needs local case logs; use report on an archived run or a fresh output directory")
    diagnostic_path = output / "decision_diagnostics.json"
    existing = json.loads(diagnostic_path.read_text()) if resume and diagnostic_path.exists() else []
    diagnostic_spent = sum(r["wall_seconds"] for r in existing)
    manifest = run_batch(cases, output, purpose=purpose, budget_seconds=max(1e-9, budget_seconds - diagnostic_spent),
                         resume=resume, root=root, workers=workers)
    rows = decision_diagnostics(
        cases, root, budget_seconds=max(0, budget_seconds - manifest["runner_seconds"]),
        output=diagnostic_path, existing=existing,
        completed_ids={c["id"] for c in manifest["cases"] if c["status"] in ("complete", "horizon_reached")},
    )
    write_csv(output / "decision_diagnostics.csv", rows)
    manifest["diagnostic_seconds"] = sum(r["wall_seconds"] for r in rows)
    manifest["total_runner_seconds"] = manifest["runner_seconds"] + manifest["diagnostic_seconds"]
    atomic_json(output / "manifest.json", manifest)
    return manifest
