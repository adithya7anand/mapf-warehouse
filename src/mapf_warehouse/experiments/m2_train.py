"""E4 training stage: train learners on the small map; select checkpoints on validation seeds.

Every run trains in the shared simulator (hidden congestion, sparse reports, live
HMM risk, rolling WHCA* and movement delays) built by the experiment runner.
Training episodes use seeds derived from one protocol training seed and
alternate the configured loads. Greedy validation rollouts on the reserved
validation seeds choose the retained checkpoint; held-out seeds are never used.
"""

import fcntl
import json
import logging
import os
import subprocess
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from mapf_warehouse.assignment.baselines import NearestRobotGreedy, RiskAwareGreedy
from mapf_warehouse.assignment.double_dqn import DoubleDQNAgent
from mapf_warehouse.assignment.dqn import DQNAgent
from mapf_warehouse.assignment.dqn_v2 import ResidualDQNAgent
from mapf_warehouse.assignment.es_v2 import ResidualEvolutionStrategy
from mapf_warehouse.assignment.q_learning import TabularQLearning
from mapf_warehouse.assignment.q_learning_v2 import ResidualTabularQ
from mapf_warehouse.assignment.state import AssignAction, WaitAction
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m2_config import V2_ALGORITHMS, M2Config
from mapf_warehouse.experiments.runner import build_environment
from mapf_warehouse.experiments.storage import atomic_json, provenance, write_csv
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline

TERMINAL = ("complete", "training_timeout", "episode_timeout", "planning_timeout",
            "budget_timeout", "not_run_budget", "error")
RUN_KEYS = ("selected_checkpoint", "final_checkpoint", "selected_episode",
            "selected_validation_mean_reward", "final_validation_mean_reward",
            "hidden_size", "episodes_completed")


def make_learner(spec: dict, seed: int, config: M2Config):
    """Construct a learner; epsilon decays over half the training steps unless set.

    v2 learners count exploration in episodes (they act only at decision ticks)
    and use the configured candidate count and greedy risk weight for their prior.
    """
    hyperparameters = dict(spec["hyperparameters"])
    if spec["algorithm"] in V2_ALGORITHMS:
        hyperparameters["risk_weight"] = config.policy_risk_weight
        if spec["algorithm"] == "es_v2":
            # Parameter-space exploration only: no epsilon schedule.
            return ResidualEvolutionStrategy(seed=seed, candidate_count=config.candidate_count,
                                             **hyperparameters)
        hyperparameters.setdefault("epsilon_decay_episodes", max(1, config.episodes // 2))
        if spec["algorithm"] == "tabular_v2":
            return ResidualTabularQ(seed=seed, **hyperparameters)
        return ResidualDQNAgent(seed=seed, candidate_count=config.candidate_count,
                                double_dqn=spec["algorithm"] == "double_dqn_v2",
                                **hyperparameters)
    decay_steps = max(1, config.episodes * config.horizon // 2)
    if spec["algorithm"] == "tabular":
        if "epsilon_decay" not in hyperparameters:
            start = float(hyperparameters.get("epsilon", 1.0))
            end = float(hyperparameters.get("epsilon_min", 0.05))
            if not 0 < end <= start:
                raise ValueError("automatic tabular decay needs 0 < epsilon_min <= epsilon")
            hyperparameters["epsilon_decay"] = (end / start) ** (1.0 / decay_steps)
        return TabularQLearning(seed=seed, **hyperparameters)
    hyperparameters.setdefault("epsilon_decay_steps", decay_steps)
    agent_class = DoubleDQNAgent if spec["algorithm"] == "double_dqn" else DQNAgent
    return agent_class(seed=seed, **hyperparameters)


def portable_path(path: Path, root: Path) -> str:
    """Repository-relative when inside the repository (as committed configs need)."""
    resolved = path.resolve()
    return str(resolved.relative_to(root.resolve())) if resolved.is_relative_to(root.resolve()) \
        else str(resolved)


def checkpoint_suffix(algorithm: str) -> str:
    return ".json" if algorithm in ("tabular", "tabular_v2") else ".npz"


def save_checkpoint(learner, path: Path) -> None:
    """Atomic write, so an interrupted run never leaves a truncated checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(learner, "checkpoint_payload"):
        # Compact JSON: Q-tables reach millions of characters when indented.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(learner.checkpoint_payload(), separators=(",", ":"),
                                        allow_nan=False))
        os.replace(temporary, path)
        return
    temporary = path.with_name(path.name + ".tmp.npz")
    learner.save(temporary)
    os.replace(temporary, path)


def table_covers(policy: TabularQLearning, context) -> bool:
    """Whether any valid action of this decision has a learned table entry."""
    state = policy._state_key(context)
    return any((state, policy._action_key(context, action)) in policy.q_values
               for action in context.valid_actions)


def rollout(policy, environment, seed: int, steps: int, *, reference=None) -> dict:
    """Greedy (exploration-free) episode with decision-level diagnostics.

    ``assignable`` counts decisions where at least one assignment was valid.
    ``agree`` counts assignable decisions where the policy chose the same action
    as ``reference`` (nearest-greedy), evaluated counterfactually on the same
    context without acting on it.
    """
    environment.reset(seed=seed)
    stats = {"reward": 0.0, "ticks": 0, "assignable": 0, "waits_when_assignable": 0,
             "agree": 0, "nearest_choice": 0, "table_covered": 0, "completed": 0}
    for _ in range(steps):
        context = environment.decision_context()
        action = policy.select_action(context, explore=False)
        if any(isinstance(candidate, AssignAction) for candidate in context.valid_actions):
            stats["assignable"] += 1
            stats["waits_when_assignable"] += isinstance(action, WaitAction)
            if reference is not None:
                stats["agree"] += reference.select_action(context) == action
            stats["nearest_choice"] += action == context.valid_actions[0]
            if isinstance(policy, TabularQLearning):
                stats["table_covered"] += table_covers(policy, context)
        transition = environment.step(action)
        stats["reward"] += transition.reward
        stats["ticks"] += 1
        stats["completed"] += len(transition.info["completed_task_ids"])
        if transition.done:
            break
    final = environment.observation()
    stats["final_backlog"] = len(final.pending_tasks) + sum(not r.idle for r in final.robots)
    return stats


class Validator:
    """Greedy rollouts on every validation seed under every configured load.

    Environments carry the v2 decision extras when any configured learner is a
    v2 learner; the extras use static distances only and change no decision of
    the other policies.
    """

    def __init__(self, config: M2Config, root: Path = ROOT):
        self.config = config
        rich = any(spec["algorithm"] in V2_ALGORITHMS for spec in config.learners)
        self.environments = {
            name: build_environment(config.episode_config("small", rate, config.validation_seeds[0]),
                                    root)[0]
            for name, rate in config.loads
        }
        for environment in self.environments.values():
            environment.rich_context = rich

    def score(self, policy) -> tuple[float, list[dict]]:
        rows = []
        reference = NearestRobotGreedy()
        for name, _rate in self.config.loads:
            for seed in self.config.validation_seeds:
                with deadline(self.config.episode_timeout_seconds, "episode_timeout"):
                    stats = rollout(policy, self.environments[name], seed, self.config.horizon,
                                    reference=reference)
                rows.append({"load": name, "validation_seed": seed, **stats})
        return sum(row["reward"] for row in rows) / len(rows), rows


def baseline_scores(config: M2Config, validator: Validator) -> list[dict]:
    rows = []
    for name, policy in (("nearest", NearestRobotGreedy()),
                         ("risk_aware", RiskAwareGreedy(config.policy_risk_weight))):
        mean, details = validator.score(policy)
        rows.extend({"policy": name, "validation_mean_reward": mean, **row} for row in details)
    return rows


def train_run(config: M2Config, spec: dict, training_seed: int, directory: Path,
              seconds: float, root: Path = ROOT) -> dict:
    """Train one learner/seed pair; keep partial logs and checkpoints on timeout."""
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    training_rows, validation_rows = [], []
    # The best checkpoint's file name carries its episode, and the previous best is
    # removed only after the record is updated, so an interruption at any point
    # leaves the recorded episode and its file consistent.
    best = {"score": None, "episode": None, "path": None}
    status, error = "complete", None
    suffix = checkpoint_suffix(spec["algorithm"])
    final_path = directory / f"final{suffix}"
    events = (directory / "events.jsonl").open("a")
    try:
        with deadline(seconds, "training_timeout"):
            learner = make_learner(spec, training_seed, config)
            first_seed = config.training_episode_seed(training_seed, 0)
            environments = {
                name: build_environment(config.episode_config("small", rate, first_seed), root)[0]
                for name, rate in config.loads
            }
            for environment in environments.values():
                environment.rich_context = spec["algorithm"] in V2_ALGORITHMS
            validator = Validator(config, root)
            for episode in range(config.episodes):
                load, _rate = config.training_load(episode)
                seed = config.training_episode_seed(training_seed, episode)
                episode_started = perf_counter()
                with deadline(config.episode_timeout_seconds, "episode_timeout"):
                    training_return = learner.train_episode(environments[load], seed=seed,
                                                            max_steps=config.horizon)
                row = {
                    "episode": episode + 1, "load": load, "training_return": training_return,
                    "epsilon": float(learner.epsilon), "truncated": learner.last_episode_truncated,
                    "seconds": perf_counter() - episode_started,
                }
                training_rows.append(row)
                events.write(json.dumps({"training": row}) + "\n")
                if (episode + 1) % config.validation_every == 0 or episode + 1 == config.episodes:
                    score, details = validator.score(learner)
                    assignable = sum(d["assignable"] for d in details)
                    summary = {
                        "episode": episode + 1, "validation_mean_reward": score,
                        "wait_rate_when_assignable":
                            sum(d["waits_when_assignable"] for d in details) / assignable
                            if assignable else None,
                        "agreement_with_nearest":
                            sum(d["agree"] for d in details) / assignable if assignable else None,
                        "validation_completed": sum(d["completed"] for d in details),
                        "validation_final_backlog": sum(d["final_backlog"] for d in details),
                    }
                    validation_rows.append(summary)
                    events.write(json.dumps({"validation": summary}) + "\n")
                    events.flush()
                    if best["score"] is None or score > best["score"]:
                        path = directory / f"best-ep{episode + 1:05d}{suffix}"
                        save_checkpoint(learner, path)
                        previous = best["path"]
                        best = {"score": score, "episode": episode + 1, "path": path}
                        if previous is not None:
                            previous.unlink(missing_ok=True)
            save_checkpoint(learner, final_path)
    except DeadlineExceeded as exc:
        status, error = exc.kind, str(exc)
    except Exception as exc:
        # Retained as an explicit failed run (never silently retried); the CLI exits nonzero.
        logging.getLogger(__name__).exception("M2 training run %s-%s failed",
                                              spec["name"], training_seed)
        status, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        events.close()
    write_csv(directory / "training.csv", training_rows)
    write_csv(directory / "validation.csv", validation_rows)
    result = {
        "status": status, "error": error, "learner": spec["name"], "algorithm": spec["algorithm"],
        "training_seed": training_seed, "episodes_completed": len(training_rows),
        "validation_points": len(validation_rows),
        "selected_episode": best["episode"], "selected_validation_mean_reward": best["score"],
        "final_validation_mean_reward":
            validation_rows[-1]["validation_mean_reward"] if validation_rows else None,
        "selected_checkpoint": portable_path(best["path"], root)
        if best["path"] is not None and best["path"].exists() else None,
        "final_checkpoint": portable_path(final_path, root) if final_path.exists() else None,
        # Network width as built (v2 networks default to 64; tabular rows keep 32).
        "hidden_size": spec["hyperparameters"].get(
            "hidden_size", 64 if spec["algorithm"] in ("dqn_v2", "double_dqn_v2")
            else 32),
        "runtime_seconds": perf_counter() - started,
    }
    atomic_json(directory / "result.json", result)
    return result


def _check_final(config: M2Config, source: dict, root: Path) -> None:
    if source["source_dirty"]:
        raise ValueError("final M2 training requires the approved local source/config commit")
    for path in config.inputs(root):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("final M2 inputs must be committed inside the repository")
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch",
                                  str(path.resolve().relative_to(root.resolve()))],
                                 cwd=root, capture_output=True, check=False)
        if tracked.returncode:
            raise ValueError("final M2 inputs must be committed inside the repository")
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    splits = protocol["seed_splits"]
    post_hoc = protocol.get("post_hoc_seed_splits", {})
    for field, split in (("training_seeds", "training"), ("validation_seeds", "validation"),
                         ("evaluation_seeds", "evaluation")):
        # Drop-14 adds fresh post-hoc splits; a run may draw from either family.
        allowed = set(splits[split]) | set(post_hoc.get(split, []))
        if not set(getattr(config, field)) <= allowed:
            raise ValueError(f"M2 {field} must come from the protocol {split} split")
    paths = subprocess.check_output(["git", "ls-files", "configs/experiments"], cwd=root,
                                    text=True).splitlines()
    if not any(json.loads((root / p).read_text()) == config.to_dict()
               for p in paths if p.endswith(".json")):
        raise ValueError("final M2 configuration must exactly match a committed JSON file")


def _start_attempt(run: dict, output: Path, manifest: dict) -> Path:
    attempt = output / "runs" / run["id"] / f"attempt-{len(run['attempts']) + 1:03d}"
    run["status"] = "running"
    run["attempts"].append({"directory": str(attempt.relative_to(output)),
                            "started_utc": datetime.now(UTC).isoformat()})
    atomic_json(output / "manifest.json", manifest)
    return attempt


def _finish_attempt(config: M2Config, run: dict, attempt: Path, result: dict, limit: float,
                    manifest: dict, output: Path) -> None:
    if result["status"] == "training_timeout" and limit < config.run_timeout_seconds:
        result["status"] = "budget_timeout"
        atomic_json(attempt / "result.json", result)
    run["status"] = result["status"]
    run["attempts"][-1].update({"finished_utc": datetime.now(UTC).isoformat(),
                                "status": result["status"]})
    for key in RUN_KEYS:
        run[key] = result[key]
    manifest["spent_seconds"] += result["runtime_seconds"]
    atomic_json(output / "manifest.json", manifest)


def _interrupt_attempt(run: dict, exc: BaseException, seconds: float, manifest: dict,
                       output: Path) -> None:
    """A training worker died: as for an interrupted sequential run, resume retries the run."""
    run["status"] = "interrupted"
    run["attempts"][-1].update({"finished_utc": datetime.now(UTC).isoformat(),
                                "status": "interrupted", "error": f"{type(exc).__name__}: {exc}"})
    manifest["spent_seconds"] += seconds
    atomic_json(output / "manifest.json", manifest)


def _train_parallel(config: M2Config, manifest: dict, output: Path, specs: dict, root: Path,
                    workers: int) -> None:
    """Train runnable runs on ``workers`` processes; only this process writes the manifest.

    Each running run reserves its time allowance. A run starts with the full
    ``run_timeout_seconds`` while that fits in the budget after the reserved
    allowances; it starts with less only when no other run is in flight (as
    the sequential loop would give it), so the budget is never overcommitted.

    ``train_run`` records its own failures. A worker that dies leaves its run
    ``interrupted``: no further run starts, the running ones finish, and
    training stops with an error; a resume retries the interrupted runs.
    """
    queue = [run for run in manifest["runs"] if run["status"] not in TERMINAL]
    running: dict = {}
    failure: BaseException | None = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while running or (queue and failure is None):
            while failure is None and queue and len(running) < workers:
                run = queue[0]
                reserved = sum(limit for _run, _attempt, limit, _started in running.values())
                remaining = config.budget_seconds - manifest["spent_seconds"] - reserved
                if running and remaining < config.run_timeout_seconds:
                    break
                queue.pop(0)
                if remaining <= 0:
                    run["status"] = "not_run_budget"
                    atomic_json(output / "manifest.json", manifest)
                    continue
                limit = min(config.run_timeout_seconds, remaining)
                attempt = _start_attempt(run, output, manifest)
                try:
                    future = pool.submit(train_run, config, specs[run["learner"]],
                                         run["training_seed"], attempt, limit, root)
                except BrokenProcessPool as exc:  # a worker has already died
                    failure = exc
                    _interrupt_attempt(run, exc, 0.0, manifest, output)
                    break
                running[future] = (run, attempt, limit, perf_counter())
            if not running:
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                run, attempt, limit, started = running.pop(future)
                try:
                    result = future.result()
                except Exception as exc:  # the worker process died
                    logging.getLogger(__name__).exception("M2 training worker %s failed",
                                                          run["id"])
                    failure = failure or exc
                    _interrupt_attempt(run, exc, perf_counter() - started, manifest, output)
                    print(f"{run['id']}: interrupted", flush=True)
                    continue
                _finish_attempt(config, run, attempt, result, limit, manifest, output)
                print(f"{run['id']}: {run['status']} ({result['runtime_seconds']:.1f}s)",
                      flush=True)
    if failure is not None:
        raise RuntimeError("an M2 training worker failed; resume to retry its interrupted "
                           "runs") from failure


def run_training(config: M2Config, output: Path, *, purpose: str = "pilot", resume: bool = False,
                 root: Path = ROOT, workers: int = 1) -> dict:
    """Train every learner/seed pair under one budget; resumable after interruption.

    ``workers`` > 1 trains the learner/seed runs on a process pool (see
    :func:`_train_parallel`); every run is the same deterministic computation
    either way (its own learner seed, episode seeds and validation seeds).
    """
    if purpose not in ("smoke", "pilot", "final"):
        raise ValueError("invalid M2 purpose")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    source = provenance([config], root)
    if purpose == "final":
        _check_final(config, source, root)
    output = output.resolve()
    if resume:
        if not (output / "manifest.json").exists():
            raise ValueError("resume needs an existing M2 manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process is writing this M2 run") from exc
        if resume:
            manifest = json.loads((output / "manifest.json").read_text())
            if manifest["config"] != config.to_dict() or manifest["purpose"] != purpose:
                raise ValueError("resume config/purpose mismatch")
            for key in ("source_sha256", "input_sha256", "python", "packages"):
                if manifest["provenance"][key] != source[key]:
                    raise ValueError(f"resume {key} mismatch; start a new run")
        else:
            baseline_started = perf_counter()
            baseline_status = "complete"
            try:
                with deadline(config.budget_seconds, "budget_timeout"):
                    validator = Validator(config, root)
                    baselines = baseline_scores(config, validator)
            except DeadlineExceeded as exc:
                baseline_status, baselines = exc.kind, []
            write_csv(output / "baseline_validation.csv", baselines)
            manifest = {
                "schema_version": 1, "purpose": purpose, "config": config.to_dict(),
                "created_utc": datetime.now(UTC).isoformat(), "provenance": source,
                "selection_metric": "validation_mean_reward (mean total reward over validation "
                                    "seeds x loads; higher is better)",
                "baseline_validation_mean_reward": {
                    name: next((r["validation_mean_reward"] for r in baselines if r["policy"] == name), None)
                    for name in ("nearest", "risk_aware")
                },
                "baseline_status": baseline_status,
                "baseline_seconds": perf_counter() - baseline_started,
                "spent_seconds": perf_counter() - baseline_started,
                "runs": [{"id": f"{spec['name']}-{seed}", "learner": spec["name"],
                          "algorithm": spec["algorithm"], "training_seed": seed,
                          "status": "pending", "attempts": []}
                         for spec in config.learners for seed in config.training_seeds],
            }
            atomic_json(output / "config.json", config.to_dict())
        atomic_json(output / "manifest.json", manifest)
        specs = {spec["name"]: spec for spec in config.learners}
        if workers > 1:
            manifest["workers"] = workers
        for run in manifest["runs"]:
            if run["status"] == "running":
                # Interrupted attempt: recover a written result, otherwise charge the
                # full run allowance (its true cost is unknown) and rerun separately.
                last = output / run["attempts"][-1]["directory"] / "result.json"
                if last.exists():
                    recovered = json.loads(last.read_text())
                    run["status"] = recovered["status"]
                    run["attempts"][-1]["status"] = recovered["status"]
                    for key in ("selected_checkpoint", "final_checkpoint", "selected_episode",
                                "selected_validation_mean_reward", "final_validation_mean_reward",
                                "hidden_size", "episodes_completed"):
                        run[key] = recovered[key]
                    manifest["spent_seconds"] += recovered["runtime_seconds"]
                else:
                    run["attempts"][-1]["status"] = "interrupted"
                    manifest["spent_seconds"] += config.run_timeout_seconds
                atomic_json(output / "manifest.json", manifest)
            if workers > 1 or run["status"] in TERMINAL:
                continue
            remaining = config.budget_seconds - manifest["spent_seconds"]
            if remaining <= 0:
                run["status"] = "not_run_budget"
                atomic_json(output / "manifest.json", manifest)
                continue
            limit = min(config.run_timeout_seconds, remaining)
            attempt = _start_attempt(run, output, manifest)
            result = train_run(config, specs[run["learner"]], run["training_seed"], attempt,
                               limit, root)
            _finish_attempt(config, run, attempt, result, limit, manifest, output)
        if workers > 1:
            _train_parallel(config, manifest, output, specs, root, workers)
        write_csv(output / "runs.csv", [{k: v for k, v in r.items() if k != "attempts"}
                                        for r in manifest["runs"]])
        return manifest
