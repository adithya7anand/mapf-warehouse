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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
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


def require_resume_results(cases: list[dict], output: Path) -> None:
    """Reject archived terminal attempts before a runner rewrites compact evidence.

    Interrupted/unstarted attempts can be retried without a result. Terminal
    attempts cannot: their result is needed to reconstruct the exported tables.
    Supports the shared batch and the M1/M3 study attempt layouts.
    """
    for case in cases:
        if case["status"] in ("pending", "running", "interrupted", "not_run_budget"):
            continue
        attempt = case["attempts"][-1] if case["attempts"] else None
        if attempt is not None:
            path = (output / attempt["result"] if "result" in attempt
                    else output / attempt["directory"] / "result.json")
        if attempt is None or not path.is_file():
            raise ValueError(f"resume needs local case logs (missing result for {case['id']}); "
                             "use report on an archived run or a fresh output directory")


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


# Parallel batches reserve each running case's episode allowance plus this margin
# (result files are written after the episode's own deadline).
PARALLEL_RESERVE_MARGIN_SECONDS = 30.0


def _execute_case(config_data: dict, attempt_dir: str, limit: float | None, root: str,
                  decisions: bool = False) -> tuple[str, float]:
    """Run one case into its attempt directory; return (status, wall seconds).

    Module-level so a process pool can run it. ``limit`` is the remaining batch
    budget (a ``budget_timeout`` deadline); ``None`` leaves only the episode's own
    deadline (parallel batches reserve that allowance up front instead).
    """
    directory = Path(attempt_dir)
    started = perf_counter()
    try:
        with (directory / "events.jsonl").open("w", buffering=1) as journal:
            def record(tick):
                journal.write(json.dumps(tick, allow_nan=False) + "\n")
            if limit is None:
                result = run_episode(EpisodeConfig(**config_data), root=Path(root),
                                     on_tick=record, decisions=decisions)
            else:
                # As before drop-15, the configuration is built inside the budget
                # deadline: an exhausted budget then stops the case at once.
                with deadline(limit, "budget_timeout"):
                    result = run_episode(EpisodeConfig(**config_data), root=Path(root),
                                         on_tick=record, decisions=decisions)
    except Exception as exc:
        if not isinstance(exc, DeadlineExceeded):
            logging.getLogger(__name__).exception("Episode %s failed", directory.parent.name)
        # Unexpected errors remain visible. The CLI exits unsuccessfully.
        result = {"config": config_data, "metrics": {
            "status": exc.kind if isinstance(exc, DeadlineExceeded) else "error",
            "error": f"{type(exc).__name__}: {exc}",
            "measurement_complete": False,
        }, "tasks": [], "ticks": []}
    atomic_json(directory / "result.json", result)
    write_csv(directory / "tasks.csv", result["tasks"])
    write_csv(directory / "ticks.csv", result["ticks"])
    return result["metrics"]["status"], perf_counter() - started


def _new_attempt(case: dict, output: Path) -> tuple[Path, dict]:
    attempt_dir = output / "cases" / case["id"] / f"attempt-{len(case['attempts']) + 1:03d}"
    attempt_dir.mkdir(parents=True)
    attempt = {"directory": str(attempt_dir.relative_to(output)), "status": "running"}
    case["attempts"].append(attempt)
    case["status"] = "running"
    return attempt_dir, attempt


def _run_parallel(manifest: dict, output: Path, *, budget_seconds: float, root: Path,
                  workers: int, decisions: bool) -> None:
    """Run the runnable cases on ``workers`` processes; only this process writes the manifest.

    A case starts only when its episode allowance (``episode_timeout_seconds`` plus
    a margin) still fits in the budget after every running case's allowance, so
    the summed case seconds never exceed the budget and no running episode is
    cut for budget reasons. Cases that cannot fit are marked ``not_run_budget``.

    A worker that dies (or any failure outside the episode, which
    :func:`_execute_case` records itself) leaves its case ``interrupted``, as a
    vanished sequential batch does: no further case starts, the running ones
    finish, and the batch stops with an error; a resume reruns those cases.
    """
    queue = [case for case in manifest["cases"]
             if case["status"] in ("pending", "interrupted", "not_run_budget")]
    spent = sum(a.get("wall_seconds", 0) for c in manifest["cases"] for a in c["attempts"])
    running: dict = {}
    failure: BaseException | None = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while running or (queue and failure is None):
            while failure is None and queue and len(running) < workers:
                case = queue[0]
                need = case["config"]["episode_timeout_seconds"] + PARALLEL_RESERVE_MARGIN_SECONDS
                if spent + sum(r[2] for r in running.values()) + need > budget_seconds:
                    if running:
                        break
                    queue.pop(0)
                    case["status"] = "not_run_budget"
                    atomic_json(output / "manifest.json", manifest)
                    continue
                queue.pop(0)
                attempt_dir, attempt = _new_attempt(case, output)
                atomic_json(output / "manifest.json", manifest)
                try:
                    future = pool.submit(_execute_case, case["config"], str(attempt_dir), None,
                                         str(root), decisions)
                except BrokenProcessPool as exc:  # a worker has already died
                    failure = exc
                    case["status"] = "interrupted"
                    attempt.update(status="interrupted", wall_seconds=0.0,
                                   error=f"{type(exc).__name__}: {exc}")
                    atomic_json(output / "manifest.json", manifest)
                    break
                running[future] = (case, attempt, need, perf_counter())
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                case, attempt, _need, submitted = running.pop(future)
                try:
                    status, seconds = future.result()
                except Exception as exc:  # the worker died, or failed outside the episode
                    logging.getLogger(__name__).exception("Worker for case %s failed", case["id"])
                    failure = failure or exc
                    status, seconds = "interrupted", perf_counter() - submitted
                    attempt["error"] = f"{type(exc).__name__}: {exc}"
                case["status"] = status
                attempt.update(status=status, wall_seconds=seconds)
                spent += seconds
                atomic_json(output / "manifest.json", manifest)
                print(f"{case['id']}: {status} ({seconds:.2f}s)", flush=True)
    if failure is not None:
        raise RuntimeError("a batch worker failed; resume the batch to rerun its interrupted "
                           "cases") from failure


def run_batch(configs: list[EpisodeConfig], output: Path, *, purpose: str = "pilot",
              budget_seconds: float = 3600, resume: bool = False, root: Path = ROOT,
              workers: int = 1, decisions: bool = False) -> dict:
    """Resume only interrupted/unstarted cases; terminal failures are retained.

    Budget is a total across attempts, including previous invocations. An
    explicit larger cap can resume not_run_budget entries. A kernel lock
    prevents concurrent writers and is released automatically on process exit.

    ``workers`` > 1 runs cases on a process pool (see :func:`_run_parallel` for
    its budget rule); each case is the same deterministic episode either way.
    ``decisions`` records every decision of every case (``run_episode``'s
    :class:`~mapf_warehouse.experiments.decisions.DecisionRecorder`) and writes
    them, one row per case, to ``decisions.csv`` next to ``episodes.csv``.
    """
    if purpose not in ("smoke", "pilot", "final") or not isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError("invalid purpose or budget")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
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
            if manifest.get("decisions", False) != decisions:
                raise ValueError("resume decision recording differs from recorded batch")
            for field in ("source_sha256", "input_sha256", "python", "packages"):
                if manifest["provenance"][field] != source[field]:
                    raise ValueError(f"resume {field} differs; start a new batch")
            require_resume_results(manifest["cases"], output)
        else:
            manifest = {
                "schema_version": 1, "purpose": purpose,
                "created_utc": datetime.now(UTC).isoformat(),
                "config_hash": config_hash, "provenance": source,
                **({"decisions": True} if decisions else {}),
                "cases": [{"id": fingerprint(c.to_dict())[:16], "config": c.to_dict(),
                           "streams": c.streams(), "status": "pending", "attempts": []}
                          for c in configs],
            }
            atomic_json(output / "config.json", config_data)
        manifest["budget_seconds"] = budget_seconds
        if workers > 1:
            manifest["workers"] = workers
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
        if workers > 1:
            _run_parallel(manifest, output, budget_seconds=budget_seconds, root=root,
                          workers=workers, decisions=decisions)
        for case in manifest["cases"] if workers == 1 else ():
            if case["status"] not in ("pending", "interrupted", "not_run_budget"):
                continue
            spent = sum(a.get("wall_seconds", 0) for c in manifest["cases"] for a in c["attempts"])
            remaining = budget_seconds - spent
            if remaining <= 0:
                case["status"] = "not_run_budget"
                atomic_json(output / "manifest.json", manifest)
                continue
            attempt_dir, attempt = _new_attempt(case, output)
            atomic_json(output / "manifest.json", manifest)
            case["status"], seconds = _execute_case(case["config"], str(attempt_dir), remaining,
                                                    str(root), decisions)
            attempt.update(status=case["status"], wall_seconds=seconds)
            atomic_json(output / "manifest.json", manifest)
            print(f"{case['id']}: {case['status']} ({attempt['wall_seconds']:.2f}s)", flush=True)
        rows, decision_rows = [], []
        for case in manifest["cases"]:
            metrics, counts = {}, {}
            if case["attempts"]:
                result_file = output / case["attempts"][-1]["directory"] / "result.json"
                if result_file.exists():
                    saved = json.loads(result_file.read_text())
                    metrics, counts = saved["metrics"], saved.get("decisions", {})
            rows.append({"case_id": case["id"], **case["config"], **metrics, "status": case["status"]})
            if decisions:
                config = case["config"]
                decision_rows.append({
                    "case_id": case["id"], "status": case["status"],
                    **{key: config[key] for key in ("map_name", "arrival_rate", "seed", "policy",
                                                    "policy_checkpoint", "condition")},
                    **counts})
        write_csv(output / "episodes.csv", rows)
        if decisions:
            write_csv(output / "decisions.csv", decision_rows)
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
