"""Drop 6 job grid, budgeted execution with resume, and exported tables.

Job kinds: ``live`` (E6 and E7 live sweeps), ``static`` (E7 replication of
the historical static-risk failure) and ``small`` (E8 CBS references). The
pilot uses validation seeds/scenarios; final mode requires committed source,
an exactly committed configuration and reserved evaluation seeds.
"""

import csv
import fcntl
import json
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m3_config import M3Config
from mapf_warehouse.experiments.m3_routing import (
    live_episode,
    one_shot,
    proposal_map,
    risk_snapshot,
    rolling_replay,
    scenario_instance,
    single_agent_window,
    small_instance,
)
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    provenance,
    require_resume_results,
    write_csv,
)
from mapf_warehouse.models import Agent
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline


def _live(config: M3Config, *, study: str, map_name: str, scenario: int, seed: int, fleet: int,
          planner: str, condition: str, factor: str = "default", level=None, **overrides) -> dict:
    job = {"kind": "live", "study": study, "map_name": map_name, "scenario": scenario,
           "seed": seed, "fleet": fleet, "planner": planner, "condition": condition,
           "factor": factor, "level": level, "window_size": config.window_size,
           "commit_steps": config.commit_steps, "ecbs_weight": config.ecbs_weight,
           "risk_weight": config.risk_weight, "risk_wait_penalty": config.risk_wait_penalty}
    if planner == "ca_star":
        # Input-order CA* plans full trips and ignores risk and wait penalties.
        job.update(window_size=None, ecbs_weight=None, risk_weight=0.0, risk_wait_penalty=0.0)
    elif planner == "whca_star":
        job["ecbs_weight"] = None
    job.update(overrides)
    return job


def jobs_for(config: M3Config, *, final: bool) -> list[dict]:
    """Cheap deterministic studies first; live instances interleave maps.

    If the budget runs out, the last live instances are dropped evenly from
    both maps (marked ``not_run_budget``) instead of losing a whole map.
    """
    seeds = config.evaluation_seeds if final else config.validation_seeds
    scenarios = config.evaluation_scenarios if final else config.validation_scenarios
    instances = list(zip(scenarios, seeds, strict=True))
    if not final:
        instances = instances[:config.pilot_instances]
    jobs = []
    static = config.static_scenarios if final else config.static_validation_scenarios
    for scenario in static:
        for name in config.maps:
            jobs.append({"kind": "static", "study": "E7", "map_name": name, "scenario": scenario})
    small_seeds = seeds if final else seeds[:config.pilot_small_seeds]
    windows = config.small_windows_per_seed if final else config.pilot_small_windows
    for seed in small_seeds:
        for window in range(windows):
            for name in config.maps:
                jobs.append({"kind": "small", "study": "E8", "map_name": name, "seed": seed,
                             "window": window})
    for scenario, seed in instances:
        for name in config.maps:
            for fleet in config.fleets:
                for planner in config.planners:
                    conditions = ("no_risk",) if planner == "ca_star" else config.conditions
                    for condition in conditions:
                        jobs.append(_live(config, study="E6", map_name=name, scenario=scenario,
                                          seed=seed, fleet=fleet, planner=planner,
                                          condition=condition))
    for scenario, seed in instances[:config.sweep_instances]:
        for name in config.maps:
            for planner in ("whca_star", "ecbs"):
                levels = [("window_size", w) for w in config.sweep_windows]
                levels += [("commit_steps", h) for h in config.sweep_commits]
                if planner == "ecbs":
                    levels += [("ecbs_weight", x) for x in config.sweep_ecbs_weights]
                levels += [("risk_weight", b) for b in config.sweep_risk_weights]
                for factor, level in levels:
                    jobs.append(_live(config, study="E7", map_name=name, scenario=scenario,
                                      seed=seed, fleet=config.sweep_fleet, planner=planner,
                                      condition="hmm_risk", factor=factor, level=level,
                                      **{factor: level}))
    return [{"id": fingerprint(job)[:16], "parameters": job, "status": "pending", "attempts": []}
            for job in jobs]


def static_case(config: M3Config, job: dict, root: Path) -> dict:
    """Replicate D5-C4 rolling semantics: fixed priority 0, commit h, static risk."""
    name = job["map_name"]
    warehouse = proposal_map(str(root), name)
    agents = scenario_instance(root, name, job["scenario"], config.static_agents)
    snapshot = risk_snapshot(str(root), name)
    rho_max, rho_min = max(snapshot.values()), min(snapshot.values())

    def risk(position):
        return snapshot.get(position, 0.0)

    runs = []
    for planner in config.static_planners:
        for beta in config.static_risk_weights:
            for eta in config.static_wait_penalties:
                if planner == "ecbs_full_trip" and eta:
                    continue  # the full-trip backend has no wait penalty
                options = {"planner": planner, "window_size": config.static_window_size,
                           "commit_steps": config.static_commit_steps,
                           "ecbs_weight": config.static_ecbs_weight,
                           "risk_at": risk if beta else None, "risk_weight": beta,
                           "risk_wait_penalty": eta}
                spread = beta * (rho_max - rho_min)
                row = {"planner": planner, "risk_weight": beta, "risk_wait_penalty": eta,
                       "rho_max": rho_max, "rho_min": rho_min, "risk_spread": spread,
                       # Lone-robot guarantees derived in docs/m3_experiments.md.
                       "first_wait_excluded": spread < 1 + eta,
                       "lone_arrival_guaranteed": spread < 1}
                clock = perf_counter()
                try:
                    with deadline(config.static_timeout_seconds, "timeout"):
                        result = rolling_replay(
                            warehouse, agents, ecbs_max_high_level_nodes=config.ecbs_max_high_level_nodes,
                            rotate_priority=False, max_steps=config.static_max_steps, **options)
                except DeadlineExceeded as exc:
                    if exc.kind != "timeout":
                        raise
                    result = {"status": "timeout"}
                row.update(result, wall_seconds=perf_counter() - clock)
                row["stuck_robots"] = []
                if result.get("status") == "cycle" and planner != "ecbs_full_trip":
                    for agent in agents:
                        position = tuple(result["final_positions"][agent.agent_id])
                        if position == agent.goal:
                            continue
                        alone = Agent(agent.agent_id, position, agent.goal)
                        common = {k: v for k, v in options.items()
                                  if k not in ("risk_at", "risk_weight")}
                        with_risk = single_agent_window(
                            warehouse, alone, risk_at=options["risk_at"], risk_weight=beta, **common)
                        without = single_agent_window(
                            warehouse, alone, risk_at=None, risk_weight=0.0, **common)
                        # Replaying the robot alone separates risk-only deferral from
                        # deferral that needs the other robot's reservations.
                        replays = {}
                        for label, weight in (("with_risk", beta), ("without_risk", 0.0)):
                            replay = rolling_replay(
                                warehouse, [alone], risk_at=options["risk_at"] if weight else None,
                                risk_weight=weight, rotate_priority=False,
                                ecbs_max_high_level_nodes=config.ecbs_max_high_level_nodes,
                                max_steps=config.static_max_steps, **common)
                            replays[label] = {k: replay[k] for k in ("status", "ticks", "cycle")}
                        row["stuck_robots"].append({
                            "robot": agent.agent_id, "position": list(position),
                            "goal": list(agent.goal), "risk_here": risk(position),
                            "alone_with_risk": with_risk, "alone_without_risk": without,
                            "alone_replay_with_risk": replays["with_risk"],
                            "alone_replay_without_risk": replays["without_risk"],
                        })
                runs.append(row)
    return {"status": "complete", "agents": [[list(a.start), list(a.goal)] for a in agents],
            "runs": runs}


def small_case(config: M3Config, job: dict, root: Path) -> dict:
    """All fleet sizes and planners on one window; smaller fleets are nested prefixes."""
    window, all_agents, origin = small_instance(
        root, job["map_name"], job["seed"], job["window"], config.small_rows, config.small_cols,
        max(config.small_fleets))
    specs = [("cbs", None), ("ca_star", None)]
    specs += [("ecbs_full_trip", weight) for weight in config.small_ecbs_weights]
    specs += [("whca_star", None), ("ecbs", config.ecbs_weight)]
    runs = []
    for fleet in config.small_fleets:
        agents = all_agents[:fleet]
        lower_bound = sum(distance_map(window, a.goal)[a.start] for a in agents)
        runs.extend({"fleet": fleet, "free_flow_lower_bound": lower_bound, **run}
                    for run in _small_runs(config, window, agents, specs))
    return {"status": "complete", "window_origin": list(origin),
            "passable_cells": window.rows * window.cols - len(window.obstacles),
            "agents": [[list(a.start), list(a.goal)] for a in all_agents], "runs": runs}


def _small_runs(config: M3Config, window, agents, specs) -> list[dict]:
    runs = []
    for planner, weight in specs:
        limit = config.reference_timeout_seconds if planner == "cbs" else config.small_timeout_seconds
        clock = perf_counter()
        try:
            with deadline(limit, "timeout"):
                if planner in ("cbs", "ca_star", "ecbs_full_trip"):
                    result = one_shot(window, agents, planner, ecbs_weight=weight or 1.0,
                                      max_high_level_nodes=None if planner == "ca_star"
                                      else config.cbs_max_high_level_nodes)
                else:
                    result = rolling_replay(
                        window, agents, planner=planner, window_size=config.small_window_size,
                        commit_steps=1, ecbs_weight=weight or 1.5,
                        ecbs_max_high_level_nodes=config.ecbs_max_high_level_nodes,
                        rotate_priority=True, max_steps=config.small_max_steps)
                    result.pop("final_positions", None)
        except DeadlineExceeded as exc:
            if exc.kind != "timeout":
                raise
            result = {"status": "timeout"}
        runs.append({"planner": planner, "ecbs_weight": weight, **result,
                     "wall_seconds": perf_counter() - clock})
    return runs


def _check_final(config: M3Config, source: dict, root: Path) -> None:
    if source["source_dirty"]:
        raise ValueError("final M3 evaluation requires the approved local source/config commit")
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    if not set(config.evaluation_seeds) <= set(protocol["seed_splits"]["evaluation"]):
        raise ValueError("M3 evaluation seeds must be reserved in the common protocol")
    paths = subprocess.check_output(["git", "ls-files", "configs/experiments"], cwd=root,
                                    text=True).splitlines()
    if not any(json.loads((root / p).read_text()) == config.to_dict()
               for p in paths if p.endswith(".json")):
        raise ValueError("final M3 configuration must exactly match a committed JSON file")


def run_study(config: M3Config, output: Path, *, purpose: str = "pilot", resume: bool = False,
              root: Path = ROOT, budget_seconds: float | None = None) -> dict:
    """Run or resume a study under a total runner-second cap.

    ``budget_seconds`` overrides the configured cap without changing the
    configuration that final mode checks; as in the shared harness, a larger
    explicit cap on resume can release jobs marked ``not_run_budget``.
    """
    if purpose not in ("smoke", "pilot", "final"):
        raise ValueError("invalid study purpose")
    budget = config.budget_seconds if budget_seconds is None else float(budget_seconds)
    if not budget > 0 or budget == float("inf"):
        raise ValueError("budget_seconds must be finite and positive")
    source = provenance([config], root)
    if purpose == "final":
        _check_final(config, source, root)
    output = output.resolve()
    if resume:
        if not (output / "manifest.json").exists():
            raise ValueError("resume needs an existing M3 manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process is writing this M3 study") from exc
        if resume:
            manifest = json.loads((output / "manifest.json").read_text())
            if manifest["config"] != config.to_dict() or manifest["purpose"] != purpose:
                raise ValueError("resume config/purpose mismatch")
            for key in ("source_sha256", "input_sha256", "python", "packages"):
                if manifest["provenance"][key] != source[key]:
                    raise ValueError(f"resume {key} mismatch; start a new study")
            require_resume_results(manifest["jobs"], output)
        else:
            manifest = {"schema_version": 1, "purpose": purpose, "config": config.to_dict(),
                        "created_utc": datetime.now(UTC).isoformat(), "provenance": source,
                        "jobs": jobs_for(config, final=purpose == "final")}
            atomic_json(output / "config.json", config.to_dict())
        manifest["budget_seconds"] = budget
        for case in manifest["jobs"]:
            if case["status"] == "running":
                attempt = case["attempts"][-1]
                result_path = output / attempt["result"]
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    case["status"] = result["status"]
                    attempt["wall_seconds"] = result["wall_seconds"]
                else:
                    # A vanished process has no trustworthy end time: charge a full allowance.
                    case["status"] = "interrupted"
                    attempt.update(wall_seconds=_allowance(config, case["parameters"]),
                                   estimated=True)
        atomic_json(output / "manifest.json", manifest)
        for case in manifest["jobs"]:
            if case["status"] not in ("pending", "interrupted", "not_run_budget"):
                continue
            spent = sum(a.get("wall_seconds", 0) for c in manifest["jobs"] for a in c["attempts"])
            if spent >= budget:
                case["status"] = "not_run_budget"
                atomic_json(output / "manifest.json", manifest)
                continue
            job = case["parameters"]
            directory = output / "cases" / case["id"]
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / f"attempt-{len(case['attempts']) + 1:03d}.json"
            case["attempts"].append({"result": str(result_path.relative_to(output))})
            case["status"] = "running"
            atomic_json(output / "manifest.json", manifest)
            started = perf_counter()
            ticks: list[dict] = []
            try:
                with deadline(budget - spent, "budget_timeout"):
                    if job["kind"] == "live":
                        episode = live_episode(job, config, root)
                        ticks = episode["ticks"]
                        result = {"status": episode["metrics"]["status"], "parameters": job,
                                  "metrics": episode["metrics"]}
                    elif job["kind"] == "static":
                        result = {"parameters": job, **static_case(config, job, root)}
                    else:
                        result = {"parameters": job, **small_case(config, job, root)}
            except DeadlineExceeded as exc:
                result = {"status": exc.kind, "parameters": job}
            except Exception as exc:
                logging.getLogger(__name__).exception("M3 job %s failed", case["id"])
                result = {"status": "error", "parameters": job, "error": f"{type(exc).__name__}: {exc}"}
            result["wall_seconds"] = perf_counter() - started
            atomic_json(result_path, result)
            if ticks:
                write_csv(result_path.with_suffix(".ticks.csv"), ticks)
            case["attempts"][-1]["wall_seconds"] = result["wall_seconds"]
            case["status"] = result["status"]
            atomic_json(output / "manifest.json", manifest)
            print(f"{job['study']} {job['kind']} {case['id']}: {case['status']} "
                  f"({result['wall_seconds']:.2f}s)", flush=True)
        manifest["runner_seconds"] = sum(a.get("wall_seconds", 0)
                                         for c in manifest["jobs"] for a in c["attempts"])
        atomic_json(output / "manifest.json", manifest)
        export_tables(output, manifest)
        return manifest


def _allowance(config: M3Config, job: dict) -> float:
    if job["kind"] == "live":
        return config.episode_timeout_seconds
    if job["kind"] == "static":
        runs = sum(len(config.static_risk_weights) * (1 if planner == "ecbs_full_trip"
                                                      else len(config.static_wait_penalties))
                   for planner in config.static_planners)
        return config.static_timeout_seconds * runs
    return len(config.small_fleets) * (config.reference_timeout_seconds + config.small_timeout_seconds
                                       * (3 + len(config.small_ecbs_weights)))


def _result(output: Path, case: dict) -> dict:
    if not case["attempts"]:
        return {}
    path = output / case["attempts"][-1]["result"]
    return json.loads(path.read_text()) if path.exists() else {}


def export_tables(output: Path, manifest: dict) -> None:
    """live.csv, static.csv and small.csv keep every planned job, including failures."""
    live, static, small = [], [], []
    for case in manifest["jobs"]:
        job, result = case["parameters"], _result(output, case)
        base = {"case_id": case["id"], **job, "job_status": case["status"]}
        if job["kind"] == "live":
            metrics = dict(result.get("metrics") or {})
            metrics.pop("status", None)
            live.append({**base, "status": case["status"], **metrics})
        elif job["kind"] == "static":
            if not result.get("runs"):
                static.append({**base, "status": case["status"]})
            for run in result.get("runs", []):
                static.append({**base, **{k: v for k, v in run.items()
                                          if k not in ("final_positions",)}})
        else:
            if not result.get("runs"):
                small.append({**base, "status": case["status"]})
            shared = {k: result.get(k) for k in ("window_origin", "passable_cells")}
            for run in result.get("runs", []):
                small.append({**base, **shared, **run})
    write_csv(output / "live.csv", live)
    write_csv(output / "static.csv", static)
    write_csv(output / "small.csv", small)


def read_table(path: Path) -> list[dict]:
    if not path.exists() or not path.stat().st_size:
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))
