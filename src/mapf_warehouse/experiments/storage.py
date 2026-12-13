"""Atomic manifests, immutable completed attempts and source-checked resume."""

import csv
import fcntl
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from time import perf_counter

from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import run_episode
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple))
                             else v for k, v in row.items()})


def provenance(configs: list[EpisodeConfig], root: Path) -> dict:
    source = sorted((root / "src").rglob("*.py")) + sorted((root / "tests").rglob("*.py"))
    source += sorted((root / "configs").rglob("*.json"))
    source += [root / "pyproject.toml", root / "uv.lock"]
    inputs = sorted({p.resolve() for config in configs for p in config.inputs(root)})
    changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"],
                                      cwd=root, text=True)
    paths = [line[3:].strip('"') for line in changes.splitlines()]
    input_names = {str(p.relative_to(root)) if p.is_relative_to(root) else str(p) for p in inputs}
    return {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "git_dirty": bool(changes),
        "source_dirty": any(not p.startswith(("results/", "tmp/")) or p in input_names for p in paths),
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source},
        "input_sha256": {str(p.relative_to(root)) if p.is_relative_to(root) else str(p):
                         hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib")},
        "command": sys.argv,
    }


def run_batch(configs: list[EpisodeConfig], output: Path, *, purpose: str = "pilot",
              budget_seconds: float = 3600, resume: bool = False, root: Path = ROOT) -> dict:
    """Resume only interrupted/unstarted cases; terminal failures are retained.

    Budget is a total across attempts, including previous invocations. An
    explicit larger cap can resume not_run_budget entries. A kernel lock
    prevents concurrent writers and is released automatically on process exit.
    """
    if purpose not in ("smoke", "pilot", "final") or not isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("invalid purpose or budget")
    if not configs or len({fingerprint(c.to_dict()) for c in configs}) != len(configs):
        raise ValueError("configs must be nonempty and unique")
    source = provenance(configs, root)
    if purpose == "final" and source["source_dirty"]:
        raise ValueError("final runs require committed source/configs/inputs; use pilot until approved")
    config_data = [c.to_dict() for c in configs]
    config_hash = fingerprint(config_data)
    if purpose == "final":
        for config in configs:
            for path in config.inputs(root):
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("final input files must be committed inside the repository")
                tracked_input = subprocess.run(
                    ["git", "ls-files", "--error-unmatch", str(path.resolve().relative_to(root.resolve()))],
                    cwd=root, capture_output=True, check=False,
                )
                if tracked_input.returncode:
                    raise ValueError("final input files must be committed inside the repository")
        protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
        # Drop-14 adds fresh post-hoc evaluation seeds (E5b); either family is held out.
        held_out = set(protocol["seed_splits"]["evaluation"]) | set(
            protocol.get("post_hoc_seed_splits", {}).get("evaluation", []))
        if not {c.seed for c in configs} <= held_out:
            raise ValueError("final runs must use the reserved held-out evaluation seeds")
        tracked = subprocess.check_output(["git", "ls-files", "configs/experiments"],
                                          cwd=root, text=True).splitlines()
        if not any(json.loads((root / p).read_text()) == config_data
                   for p in tracked if p.endswith(".json")):
            raise ValueError("final batch must exactly match a committed experiment config file")
    output = output.resolve()
    if resume:
        if not (output / "manifest.json").is_file():
            raise ValueError("resume requires an existing manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process is writing this batch") from exc
        if resume:
            manifest = json.loads((output / "manifest.json").read_text())
            if manifest["config_hash"] != config_hash or manifest["purpose"] != purpose:
                raise ValueError("resume config/purpose differs from recorded batch")
            for field in ("source_sha256", "input_sha256", "python", "packages"):
                if manifest["provenance"][field] != source[field]:
                    raise ValueError(f"resume {field} differs; start a new batch")
        else:
            manifest = {
                "schema_version": 1, "purpose": purpose,
                "created_utc": datetime.now(UTC).isoformat(),
                "config_hash": config_hash, "provenance": source,
                "cases": [{"id": fingerprint(c.to_dict())[:16], "config": c.to_dict(),
                           "streams": c.streams(), "status": "pending", "attempts": []}
                          for c in configs],
            }
            atomic_json(output / "config.json", config_data)
        manifest["budget_seconds"] = budget_seconds
        for case in manifest["cases"]:
            # A process that disappeared has no trustworthy end time. Charge
            # its full episode allowance, preserving its journal and attempt.
            if case["status"] == "running":
                attempt = case["attempts"][-1]
                saved = output / attempt["directory"] / "result.json"
                if saved.exists():
                    recovered = json.loads(saved.read_text())
                    case["status"] = recovered["metrics"]["status"]
                    attempt.update(status=case["status"], wall_seconds=recovered["metrics"].get(
                        "episode_wall_seconds", case["config"]["episode_timeout_seconds"]))
                    write_csv(saved.with_name("tasks.csv"), recovered["tasks"])
                    write_csv(saved.with_name("ticks.csv"), recovered["ticks"])
                else:
                    attempt.update(status="interrupted", wall_seconds_estimated=True,
                                   wall_seconds=case["config"]["episode_timeout_seconds"])
                    case["status"] = "interrupted"
        atomic_json(output / "manifest.json", manifest)
        for case in manifest["cases"]:
            if case["status"] not in ("pending", "interrupted", "not_run_budget"):
                continue
            spent = sum(a.get("wall_seconds", 0) for c in manifest["cases"] for a in c["attempts"])
            remaining = budget_seconds - spent
            if remaining <= 0:
                case["status"] = "not_run_budget"
                atomic_json(output / "manifest.json", manifest)
                continue
            attempt_dir = output / "cases" / case["id"] / f"attempt-{len(case['attempts']) + 1:03d}"
            attempt_dir.mkdir(parents=True)
            attempt = {"directory": str(attempt_dir.relative_to(output)), "status": "running"}
            case["attempts"].append(attempt)
            case["status"] = "running"
            atomic_json(output / "manifest.json", manifest)
            started = perf_counter()
            try:
                with (attempt_dir / "events.jsonl").open("w", buffering=1) as journal:
                    def record(tick):
                        journal.write(json.dumps(tick, allow_nan=False) + "\n")
                    with deadline(remaining, "budget_timeout"):
                        result = run_episode(EpisodeConfig(**case["config"]), root=root, on_tick=record)
            except Exception as exc:
                if not isinstance(exc, DeadlineExceeded):
                    logging.getLogger(__name__).exception("Episode %s failed", case["id"])
                # Unexpected errors remain visible. The CLI exits unsuccessfully.
                result = {"config": case["config"], "metrics": {
                    "status": exc.kind if isinstance(exc, DeadlineExceeded) else "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "measurement_complete": False,
                }, "tasks": [], "ticks": []}
            atomic_json(attempt_dir / "result.json", result)
            write_csv(attempt_dir / "tasks.csv", result["tasks"])
            write_csv(attempt_dir / "ticks.csv", result["ticks"])
            case["status"] = result["metrics"]["status"]
            attempt.update(status=case["status"], wall_seconds=perf_counter() - started)
            atomic_json(output / "manifest.json", manifest)
            print(f"{case['id']}: {case['status']} ({attempt['wall_seconds']:.2f}s)", flush=True)
        rows = []
        for case in manifest["cases"]:
            metrics = {}
            if case["attempts"]:
                result_file = output / case["attempts"][-1]["directory"] / "result.json"
                if result_file.exists():
                    metrics = json.loads(result_file.read_text())["metrics"]
            rows.append({"case_id": case["id"], **case["config"], **metrics, "status": case["status"]})
        write_csv(output / "episodes.csv", rows)
        manifest["runner_seconds"] = sum(a.get("wall_seconds", 0)
                                         for c in manifest["cases"] for a in c["attempts"])
        atomic_json(output / "manifest.json", manifest)
        return manifest


def batch_results(output: Path, manifest: dict) -> list[dict]:
    results = []
    for case in manifest["cases"]:
        path = (output / case["attempts"][-1]["directory"] / "result.json") if case["attempts"] else None
        if path and path.exists():
            results.append(json.loads(path.read_text()))
        else:
            results.append({"config": case["config"], "metrics": {
                "status": case["status"], "measurement_complete": False,
            }})
    return results
