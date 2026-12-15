"""Bounded E1–E3 studies with immutable per-case outcomes and matched logs."""

import fcntl
import json
import logging
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np

from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m1_config import M1Config
from mapf_warehouse.experiments.m1_data import (
    map_geometry,
    patrol_eligibility,
    simulate_log,
)
from mapf_warehouse.experiments.m1_metrics import (
    ESTIMATORS,
    log_likelihood,
    predictions,
    score_predictions,
)
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    provenance,
    require_resume_results,
    write_csv,
)
from mapf_warehouse.probabilistic.baum_welch import fit_baum_welch
from mapf_warehouse.probabilistic.hmm import HMMModel, canonicalize_states
from mapf_warehouse.probabilistic.robustness import with_emission_noise
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline


def decode_model(data):
    return HMMModel(**{key: tuple(tuple(r) if isinstance(r, list) else r for r in value)
                       for key, value in data.items()})


def parameter_errors(model, truth):
    return {field + "_rmse": float(np.sqrt(np.mean((np.asarray(getattr(model, field))
                                                   - np.asarray(getattr(truth, field)))**2)))
            for field in ("transition", "emission", "initial")}


def permutation_error(model, truth):
    """Diagnostic only; truth never participates in fitting or model selection."""
    errors = []
    for order in permutations(range(3)):
        aligned = HMMModel(
            initial=tuple(model.initial[i] for i in order),
            transition=tuple(tuple(model.transition[i][j] for j in order) for i in order),
            emission=tuple(model.emission[i] for i in order),
        )
        errors.append(sum(parameter_errors(aligned, truth).values()) / 3)
    return min(errors)


def jobs_for(config: M1Config, *, final: bool):
    jobs = []
    for noise in config.noise_levels:
        for seed in config.restart_seeds:
            jobs.append({"kind": "fit", "study": "E1", "noise": noise, "restart_seed": seed,
                             "length": config.training_length, "segments": config.training_segments})
    for length in config.learning_lengths:
        for segments in config.learning_segments:
            for seed in config.restart_seeds:
                jobs.append({"kind": "fit", "study": "E2", "noise": 0.0, "restart_seed": seed,
                                 "length": length, "segments": segments})
    seeds = config.evaluation_seeds if final else config.validation_seeds
    for seed in seeds:
        for noise in config.noise_levels:
            for missing in config.missing_probabilities:
                jobs.append({"kind": "score", "study": "E1", "seed": seed, "noise": noise, "missing": missing})
        for name in config.maps:
            for fleet in config.fleets:
                for radius in config.report_radii:
                    jobs.append({"kind": "score", "study": "E3", "seed": seed, "map_name": name,
                                     "fleet": fleet, "radius": radius, "noise": 0.0,
                                     "missing": config.map_missing_probability})
    return [{"id": fingerprint(job)[:16], "parameters": job, "status": "pending", "attempts": []}
            for job in jobs]


def _save_log(path, log):
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, states=log.states, reports=log.reports, dropout_draws=log.dropout_draws)
        temporary.replace(path)


def fit_case(config, job, output):
    truth = with_emission_noise(config.model(), job["noise"])
    steps = max(config.training_length, *config.learning_lengths)
    segments = max(config.training_segments, *config.learning_segments)
    sequences, hashes = [], []
    for seed in config.training_seeds:
        log = simulate_log(truth, seed, steps, segments, stream="m1:training")
        _save_log(output / "logs" / f"train-{job['noise']}-{seed}.npz", log)
        observed = log.observed(config.training_missing_probability)[:job["length"], :job["segments"]]
        hashes.append(fingerprint(observed.tolist()))
        sequences.extend(tuple(None if index < 0 else truth.observations[index] for index in column)
                         for column in observed.T)
    rng = np.random.default_rng(job["restart_seed"])
    initial = HMMModel(initial=tuple(rng.dirichlet(np.ones(3))),
                       transition=tuple(map(tuple, rng.dirichlet(np.ones(3), size=3))),
                       emission=tuple(map(tuple, rng.dirichlet(np.ones(3), size=3))))
    result = fit_baum_welch(sequences, initial_model=initial, max_iterations=config.max_iterations,
                            tolerance=config.tolerance_per_tick * sum(map(len, sequences)))
    # Validation observations are a separate stream even when their top-level
    # seed is also used in a diagnostic pilot. No validation labels are read.
    selection = simulate_log(truth, config.selection_seed, config.training_length,
                              config.training_segments, stream="m1:selection")
    selected_log = selection.observed(config.training_missing_probability)
    _save_log(output / "logs" / f"selection-{job['noise']}.npz", selection)
    validation_score = log_likelihood(selected_log, result.model)
    try:
        canonical = canonicalize_states(result.model)
    except ValueError:
        canonical = None
    return {
        "status": "complete", "parameters": job, "converged": result.converged,
        "iterations": result.iterations, "curve": list(result.log_likelihood_history),
        "training_log_likelihood": result.log_likelihood_history[-1],
        "validation_log_likelihood": validation_score if np.isfinite(validation_score) else None,
        "training_ticks": sum(map(len, sequences)), "observed_reports": sum(
            item is not None for sequence in sequences for item in sequence),
        "training_observation_hashes": hashes,
        "selection_observation_hash": fingerprint(selected_log.tolist()),
        "emission_order_valid": canonical is not None,
        "model": asdict(canonical) if canonical is not None else None,
        "raw_model": asdict(result.model),
        "parameter_errors": parameter_errors(canonical, truth) if canonical is not None else None,
        "permutation_invariant_mean_rmse": permutation_error(result.model, truth),
    }


def select_models(manifest, output):
    selected = {}
    for case in manifest["jobs"]:
        job = case["parameters"]
        if job["kind"] != "fit" or job["study"] != "E1" or case["status"] != "complete":
            continue
        result = json.loads((output / case["attempts"][-1]["result"]).read_text())
        if result["model"] is None or result["validation_log_likelihood"] is None:
            continue
        noise = str(job["noise"])
        previous = selected.get(noise)
        if previous is None or result["validation_log_likelihood"] > previous["validation_log_likelihood"]:
            selected[noise] = {**result, "case_id": case["id"],
                               "model_sha256": fingerprint(result["model"])}
    return selected


def score_case(config, job, output, selected, root=ROOT):
    truth = with_emission_noise(config.model(), job["noise"])
    if job["study"] == "E1":
        log = simulate_log(truth, job["seed"], config.evaluation_steps,
                           config.synthetic_segments, stream="m1:e1")
        eligible = np.ones(log.states.shape, dtype=bool)
        positions_hash = None
        log_name = f"e1-{job['noise']}-{job['seed']}.npz"
    else:
        _, _, ids = map_geometry(job["map_name"], root)
        log = simulate_log(truth, job["seed"], config.map_steps, len(ids),
                           stream=f"m1:e3:{job['map_name']}")
        eligible, positions_hash = patrol_eligibility(job["map_name"], job["seed"], config.map_steps,
                                                      job["fleet"], job["radius"], root=root)
        log_name = f"e3-{job['map_name']}-{job['seed']}.npz"
    _save_log(output / "logs" / log_name, log)
    observed = log.observed(job["missing"], eligible)
    if job["study"] == "E3":
        np.savez_compressed(output / "logs" / f"mask-{fingerprint(job)[:16]}.npz", eligible=eligible)
    picked = selected.get(str(job["noise"]))
    rows = []
    for estimator in ESTIMATORS:
        if estimator == "learned_hmm" and picked is None:
            rows.append({"estimator": estimator, "status": "model_unavailable"})
            continue
        model = decode_model(picked["model"]) if estimator == "learned_hmm" else truth
        rows.append({"estimator": estimator, "status": "complete",
                     **score_predictions(log.states, predictions(observed, model, estimator),
                                         bins=config.calibration_bins)})
    return {
        "status": "complete", "parameters": job, "estimators": rows,
        "selected_model_sha256": picked["model_sha256"] if picked else None,
        "selected_model_converged": picked["converged"] if picked else None,
        "potential_log": str(Path("logs") / log_name), "potential_hashes": log.hashes(),
        "observed_sha256": fingerprint(observed.tolist()), "patrol_sha256": positions_hash,
        "segment_ticks": int(observed.size), "segments": observed.shape[1],
        "eligible_segment_ticks": int(eligible.sum()), "reports": int((observed >= 0).sum()),
        "eligibility_rate": float(eligible.mean()),
        "report_rate_when_eligible": float((observed >= 0).sum() / eligible.sum()) if eligible.any() else None,
    }


def run_study(config: M1Config, output: Path, *, purpose="pilot", resume=False, root=ROOT):
    """Final mode requires a committed exact config and reserved held-out seeds."""
    if purpose not in ("smoke", "pilot", "final"):
        raise ValueError("invalid study purpose")
    source = provenance([config], root)
    if purpose == "final":
        if source["source_dirty"]:
            raise ValueError("final M1 evaluation requires the approved local source/config commit")
        protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
        if not set(config.evaluation_seeds) <= set(protocol["seed_splits"]["evaluation"]):
            raise ValueError("M1 evaluation seeds must be reserved in the common protocol")
        paths = subprocess.check_output(["git", "ls-files", "configs/experiments"], cwd=root,
                                        text=True).splitlines()
        if not any(json.loads((root / p).read_text()) == config.to_dict() for p in paths if p.endswith(".json")):
            raise ValueError("final M1 configuration must exactly match a committed JSON file")
    if resume:
        if not (output / "manifest.json").exists():
            raise ValueError("resume needs an existing M1 manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "logs").mkdir()
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads((output / "manifest.json").read_text())
            if manifest["config"] != config.to_dict() or manifest["purpose"] != purpose:
                raise ValueError("resume config/purpose mismatch")
            for key in ("source_sha256", "input_sha256", "python", "packages"):
                if manifest["provenance"][key] != source[key]:
                    raise ValueError(f"resume {key} mismatch")
            require_resume_results(manifest["jobs"], output)
        else:
            manifest = {"schema_version": 1, "purpose": purpose, "config": config.to_dict(),
                        "created_utc": datetime.now(UTC).isoformat(), "provenance": source,
                        "jobs": jobs_for(config, final=purpose == "final")}
            atomic_json(output / "config.json", config.to_dict())
        for case in manifest["jobs"]:
            if case["status"] == "running":
                attempt = case["attempts"][-1]
                result_path = output / attempt["result"]
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    case["status"] = result["status"]
                    attempt["wall_seconds"] = result["wall_seconds"]
                else:
                    case["status"] = "interrupted"
                    attempt.update(wall_seconds=config.fit_timeout_seconds if case["parameters"]["kind"] == "fit"
                                   else config.evaluation_timeout_seconds, estimated=True)
        atomic_json(output / "manifest.json", manifest)
        for case in manifest["jobs"]:
            if case["status"] not in ("pending", "interrupted", "not_run_budget"):
                continue
            spent = sum(a.get("wall_seconds", 0) for c in manifest["jobs"] for a in c["attempts"])
            if spent >= config.budget_seconds:
                case["status"] = "not_run_budget"
                atomic_json(output / "manifest.json", manifest)
                continue
            job = case["parameters"]
            directory = output / "cases" / case["id"]
            directory.mkdir(exist_ok=True, parents=True)
            result_path = directory / f"attempt-{len(case['attempts']) + 1:03d}.json"
            case["attempts"].append({"result": str(result_path.relative_to(output))})
            case["status"] = "running"
            atomic_json(output / "manifest.json", manifest)
            started = perf_counter()
            limit = config.fit_timeout_seconds if job["kind"] == "fit" else config.evaluation_timeout_seconds
            try:
                with deadline(min(limit, config.budget_seconds - spent), "timeout"):
                    result = (fit_case(config, job, output) if job["kind"] == "fit" else
                              score_case(config, job, output, select_models(manifest, output), root))
            except DeadlineExceeded:
                result = {"status": "timeout", "parameters": job}
            except Exception as exc:
                logging.getLogger(__name__).exception("M1 case %s failed", case["id"])
                result = {"status": "error", "parameters": job, "error": str(exc)}
            result["wall_seconds"] = perf_counter() - started
            atomic_json(result_path, result)
            case["attempts"][-1]["wall_seconds"] = result["wall_seconds"]
            case["status"] = result["status"]
            atomic_json(output / "manifest.json", manifest)
            print(f"{job['study']} {case['id']}: {case['status']} ({result['wall_seconds']:.2f}s)", flush=True)
        manifest["runner_seconds"] = sum(a.get("wall_seconds", 0)
                                         for c in manifest["jobs"] for a in c["attempts"])
        atomic_json(output / "manifest.json", manifest)
        selected = select_models(manifest, output)
        atomic_json(output / "selected_models.json", selected)
        for noise, choice in selected.items():
            atomic_json(output / f"selected_noise_{noise}.json", {
                **choice["model"], "training": {"case_id": choice["case_id"],
                "converged": choice["converged"], "validation_log_likelihood": choice["validation_log_likelihood"]},
            })
        export_tables(output, manifest)
        return manifest


def export_tables(output, manifest):
    scores, fits, calibration = [], [], []
    for case in manifest["jobs"]:
        job = case["parameters"]
        path = output / case["attempts"][-1]["result"] if case["attempts"] else None
        result = json.loads(path.read_text()) if path and path.exists() else {}
        if job["kind"] == "fit":
            fits.append({"case_id": case["id"], **job, "status": case["status"],
                         **{k: v for k, v in result.items() if k not in (
                             "parameters", "model", "raw_model", "curve", "parameter_errors")},
                         **(result.get("parameter_errors") or {})})
        else:
            shared = {k: v for k, v in result.items() if k not in ("parameters", "estimators")}
            estimators = result.get("estimators", [{"estimator": name, "status": case["status"]}
                                                   for name in ESTIMATORS])
            for estimator in estimators:
                scores.append({"case_id": case["id"], **job, **shared,
                               **{k: v for k, v in estimator.items() if k != "calibration"}})
                calibration.extend({"case_id": case["id"], **job, "estimator": estimator["estimator"], **row}
                                   for row in estimator.get("calibration", []))
    write_csv(output / "scores.csv", scores)
    write_csv(output / "fits.csv", fits)
    write_csv(output / "calibration.csv", calibration)
