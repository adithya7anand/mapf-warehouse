"""Drop-15 E5b: held-out evaluation of the retrained v2 learners (post hoc, fresh seeds).

``python -m mapf_warehouse.experiments.m2_e5b`` has three stages:

``--write``
    Reads the finished training manifests (frozen E5 ``train-v1`` and drop-15
    ``train-v2/train-<learner>``), applies the validation-winner rule
    (:func:`validation_winner`, validation seeds only), writes
    ``train-v2/validation_winner.json`` and the explicit E5b case list
    (:func:`e5b_cases`) to commit under ``configs/experiments``.
``--run``
    Runs a committed case list through the shared batch runner on several
    processes and records every decision of every episode. ``--purpose final``
    requires committed source, configs and checkpoints and the reserved
    post-hoc evaluation seeds.
``--report``
    Writes E5's report tables (``summary``, ``comparisons``, ``decision_summary``,
    with E5's columns), the confirmatory gate (``gate.csv``, ``gate.json``),
    ``descriptive_statistics.csv``, ``failures.csv`` and the full decision
    diagnostics.

The gate follows the decision rule drop-18 fixed before any E5b run
(:func:`confirmatory_gate`): one confirmatory family, the validation winner
against risk-aware greedy on backlog area in the nine map x load cells, with
Holm-adjusted exact sign tests. Every other comparison is descriptive
(unadjusted p-values and intervals).

The case list is explicit, as ``m2_pilot.pilot_cases`` builds it:
``m2_eval.evaluation_configs`` would leave out ``prior_only`` and evaluate on the
training loads. Unit of inference: the evaluation seed; a learner's outcome on a
seed is the mean over its three training seeds (as in E5). A label
``policy@condition`` marks a case run under a risk condition other than the
default ``hmm_risk``.
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mapf_warehouse.experiments.config import MAPS, ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import V1_ALGORITHMS, V2_ALGORITHMS, M2Config
from mapf_warehouse.experiments.m2_diagnostics import summarize as summarize_decisions
from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import (
    atomic_json,
    provenance,
    run_batch,
    write_csv,
)

PAPER = ROOT / "results/paper/m2"
V1_TRAINING = PAPER / "train-v1"
V1_CONFIG = ROOT / "configs/experiments/m2_study.json"
V2_TRAINING = PAPER / "train-v2"
SELECTION = PAPER / "capacity-pilot-v2/selection.json"
CASES = ROOT / "configs/experiments/m2_e5b_evaluation.json"
OUTPUT = PAPER / "e5b-v1"
WINNER = V2_TRAINING / "validation_winner.json"


def v2_config_path(learner: str, root: Path = ROOT) -> Path:
    return root / f"configs/experiments/m2_train_v2_{learner}.json"


SMALL_LIGHT, SMALL_HEAVY = 0.08, 0.22  # the v1/v2 training loads
WAREHOUSE_LIGHT, WAREHOUSE_HEAVY = 0.005, 0.05  # E5's transfer loads
WAREHOUSE_SEEDS = 10  # the first 10 evaluation seeds on each warehouse map
BASELINE_POLICIES = ("nearest", "risk_aware", "prior_only", "busy_robot_wait")
# Near-capacity information conditions on both warehouse maps (hmm_risk is the main grid).
GREEDY_CONDITIONS = ("no_risk", "hmm_assignment", "hmm_planner", "oracle_system")
LEARNER_CONDITIONS = ("no_risk", "oracle_system")
# A wall-clock guard only: E5's 120 s is raised because cases run side by side.
EPISODE_TIMEOUT_SECONDS = 600.0
REFERENCE = "risk_aware"
DEFAULT_CONDITION = "hmm_risk"
REPORT_METRICS = ("total_reward", "measurement_backlog_area", "throughput_per_tick",
                  "mean_service_time_completed")
BETTER = {"total_reward": "higher", "measurement_backlog_area": "lower",
          "throughput_per_tick": "higher", "mean_service_time_completed": "lower"}
# Drop-18's decision rule, fixed before any E5b run.
GATE_METRIC = "measurement_backlog_area"  # lower is better: policy - risk_aware per seed
GATE_COLUMNS = ("map", "arrival_rate", "policy", "n_pairs", "mean_difference", "ci_low",
                "ci_high", "wins", "losses", "ties", "sign_test_p", "holm_p", "outcome")
ALPHA = 0.05
MOST_CASES = 5  # "most cases": wins in at least 5 of the 9 cells
GATE_RULE = (
    "Primary metric measurement_backlog_area (lower is better); per evaluation seed the "
    "paired difference policy - risk_aware, the learner first averaged over its 3 training "
    "seeds (as in E5). Confirmatory family: the v2 learner chosen on validation seeds "
    "41000-41009 against risk-aware greedy in the 9 map x load cells (small 0.08/0.2/0.22; "
    "Map 1 and Map 2 0.005/0.01/0.05). Per cell: mean difference, 95% paired percentile "
    "bootstrap interval (10,000 resamples), wins/losses/ties (seeds where the policy's "
    "backlog area is lower/higher/equal), exact two-sided sign test, Holm-adjusted p across "
    "the 9 cells. A cell is a win when the mean difference is negative and Holm p < 0.05, a "
    "loss when it is positive and Holm p < 0.05, a tie otherwise. 'Most cases' means wins in "
    "at least 5 of the 9 cells. A cell with a missing seed group gets no inference "
    "(outcome 'incomplete') and enters the Holm family with p = 1, so the family stays 9. "
    "Everything else is descriptive (unadjusted p-values and intervals).")


# ---------------------------------------------------------------- inputs


def e5b_seeds(root: Path = ROOT) -> tuple[int, ...]:
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    return tuple(protocol["post_hoc_seed_splits"]["evaluation"])


def e5b_loads(selection: Path = SELECTION) -> dict[str, tuple[tuple[str, float], ...]]:
    """Light, near-capacity (capacity pilot) and heavy loads for each map."""
    chosen = json.loads(selection.read_text())
    loads = {"small": (("light", SMALL_LIGHT),
                       ("near_capacity", float(chosen["small"]["near_capacity_arrival_rate"])),
                       ("heavy", SMALL_HEAVY))}
    for name in MAPS:
        loads[name] = (("light", WAREHOUSE_LIGHT),
                       ("near_capacity", float(chosen[name]["near_capacity_arrival_rate"])),
                       ("heavy", WAREHOUSE_HEAVY))
    for name, triple in loads.items():
        rates = [rate for _, rate in triple]
        if rates != sorted(set(rates)):
            raise ValueError(f"{name}: loads must increase strictly, got {rates}")
    return loads


def load_training(output: Path, config_path: Path) -> tuple[M2Config, dict]:
    config = M2Config(**json.loads(config_path.read_text()))
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["config"] != config.to_dict():
        raise ValueError(f"{output} was produced by a different configuration than {config_path}")
    return config, manifest


def v2_trainings(root: Path = ROOT, training: Path = V2_TRAINING) -> dict:
    return {learner: load_training(training / f"train-{learner}", v2_config_path(learner, root))
            for learner in V2_ALGORITHMS}


# ---------------------------------------------------------------- validation winner


def validation_winner(trainings: dict[str, tuple[M2Config, dict]],
                      root: Path = ROOT) -> dict:
    """The v2 learner whose selected checkpoints scored best on the validation seeds.

    Measure: the mean, over the learner's training seeds, of the selected (best)
    checkpoint's ``validation_mean_reward`` (mean total reward over the
    validation seeds x the training loads; higher is better). Every learner is
    validated at the same number of checkpoints, so this max-over-checkpoints
    score is equally optimistic for each. Eligible learners have every planned
    run complete with a selected checkpoint. Ties: the higher worst seed, then
    the name. Only validation seeds enter; evaluation seeds never do.
    """
    rows, baselines = [], set()
    for learner, (config, manifest) in trainings.items():
        runs = manifest["runs"]
        planned = {(spec["name"], seed) for spec in config.learners for seed in config.training_seeds}
        eligible = ({(r["learner"], r["training_seed"]) for r in runs} == planned
                    and all(r["status"] == "complete" and r.get("selected_checkpoint")
                            for r in runs))
        points = []
        for run in runs:
            result = (root / f"{run['selected_checkpoint']}").parent / "result.json" \
                if run.get("selected_checkpoint") else None
            points.append(json.loads(result.read_text())["validation_points"]
                          if result and result.exists() else None)
        scores = {r["training_seed"]: r.get("selected_validation_mean_reward") for r in runs}
        values = [v for v in scores.values() if v is not None]
        baselines.add(json.dumps(manifest["baseline_validation_mean_reward"], sort_keys=True))
        rows.append({
            "learner": learner, "eligible": eligible,
            "statuses": {str(r["training_seed"]): r["status"] for r in runs},
            "selected_validation_mean_reward": {str(k): v for k, v in scores.items()},
            "selected_episode": {str(r["training_seed"]): r.get("selected_episode") for r in runs},
            "validation_points": sorted({p for p in points if p is not None}),
            "episodes": config.episodes, "validation_every": config.validation_every,
            "mean_selected_validation_mean_reward": float(np.mean(values)) if values else None,
            "worst_selected_validation_mean_reward": min(values) if values else None,
        })
    if len(baselines) != 1:
        raise ValueError("v2 trainings disagree on the greedy validation baselines")
    baseline = json.loads(baselines.pop())
    for row in rows:
        mean = row["mean_selected_validation_mean_reward"]
        row["mean_minus_risk_aware"] = (mean - baseline["risk_aware"]
                                        if mean is not None and baseline["risk_aware"] is not None
                                        else None)
    ranked = sorted((r for r in rows if r["eligible"]),
                    key=lambda r: (-r["mean_selected_validation_mean_reward"],
                                   -r["worst_selected_validation_mean_reward"], r["learner"]))
    if not ranked:
        raise ValueError("no v2 learner completed every training run")
    config = next(iter(trainings.values()))[0]
    return {
        "description": "Which v2 learner won checkpoint validation (drop-15). Used to pick the "
                       "v2 learner evaluated on the warehouse maps in E5b.",
        "rule": "highest mean over training seeds of the selected checkpoint's "
                "validation_mean_reward; ties: higher worst seed, then name",
        "measure": "validation_mean_reward = mean total reward (sum of r_t = -unfinished tasks "
                   "over the 700-tick episode) over validation seeds x training loads; higher "
                   "is better",
        "validation_seeds": list(config.validation_seeds),
        "validation_loads": [list(load) for load in config.loads],
        "training_seeds": list(config.training_seeds),
        "baseline_validation_mean_reward": baseline,
        "winner": ranked[0]["learner"],
        "runner_up": ranked[1]["learner"] if len(ranked) > 1 else None,
        "margin_over_runner_up": (ranked[0]["mean_selected_validation_mean_reward"]
                                  - ranked[1]["mean_selected_validation_mean_reward"])
        if len(ranked) > 1 else None,
        "learners": rows,
    }


# ---------------------------------------------------------------- case list


def _learned(manifest: dict) -> list[dict]:
    policies = []
    for run in manifest["runs"]:
        if not run.get("selected_checkpoint"):
            raise ValueError(f"training run {run['id']} has no selected checkpoint")
        policy = {"policy": run["algorithm"], "policy_checkpoint": run["selected_checkpoint"]}
        if run["algorithm"] not in V2_ALGORITHMS:
            policy["policy_hidden_size"] = run["hidden_size"]
        policies.append(policy)
    return policies


def e5b_cases(v1: tuple[M2Config, dict], v2: dict[str, tuple[M2Config, dict]], winner: str, *,
              loads: dict[str, tuple[tuple[str, float], ...]], seeds: tuple[int, ...]
              ) -> list[EpisodeConfig]:
    """Every E5b episode, warehouse maps first (the longest cases start first).

    Small map: all seeds x three loads x (nearest, risk-aware, prior-only,
    busy-robot Wait rule, 3 v1 learners x 3 training seeds, 4 v2 learners x 3).
    Each warehouse map: the first ten seeds x three loads x (the four baselines
    and the validation winner x 3); at near capacity also risk-aware greedy
    under four more risk conditions and the winner under two.
    """
    base = v2[winner][0]
    reference = base.episode_config("small", 0.1, 0)
    for config, _manifest in (v1, *v2.values()):
        if config.episode_config("small", 0.1, 0) != reference:
            raise ValueError("E5b trainings must share the simulator settings")
    v1_algorithms = {run["algorithm"] for run in v1[1]["runs"]}
    if v1_algorithms != set(V1_ALGORITHMS) or set(v2) != set(V2_ALGORITHMS):
        raise ValueError("E5b needs the three v1 and the four v2 learners")

    def case(map_name, rate, seed, policy):
        return base.episode_config(map_name, rate, seed, **policy,
                                   episode_timeout_seconds=EPISODE_TIMEOUT_SECONDS)

    baselines = [{"policy": name} for name in BASELINE_POLICIES]
    small = baselines + _learned(v1[1]) + [p for name in V2_ALGORITHMS
                                           for p in _learned(v2[name][1])]
    best = _learned(v2[winner][1])
    warehouse = baselines + best
    conditions = ([{"policy": REFERENCE, "condition": c} for c in GREEDY_CONDITIONS]
                  + [{**p, "condition": c} for c in LEARNER_CONDITIONS for p in best])
    cases = []
    for map_name in sorted(MAPS, reverse=True):
        for name, rate in loads[map_name]:
            for seed in seeds[:WAREHOUSE_SEEDS]:
                cases.extend(case(map_name, rate, seed, p) for p in warehouse)
                if name == "near_capacity":
                    cases.extend(case(map_name, rate, seed, p) for p in conditions)
    for _name, rate in loads["small"]:
        for seed in seeds:
            cases.extend(case("small", rate, seed, p) for p in small)
    return cases


def write_cases(destination: Path = CASES, *, root: Path = ROOT,
                winner_path: Path = WINNER) -> tuple[int, dict]:
    v1 = load_training(V1_TRAINING, V1_CONFIG)
    v2 = v2_trainings(root)
    winner = validation_winner(v2, root)
    cases = e5b_cases(v1, v2, winner["winner"], loads=e5b_loads(), seeds=e5b_seeds(root))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # One case per line: about 2,900 cases stay reviewable and diff-friendly.
    destination.write_text("[\n" + ",\n".join(json.dumps(c.to_dict()) for c in cases) + "\n]\n")
    atomic_json(winner_path, winner)
    return len(cases), winner


# ---------------------------------------------------------------- run


def run_e5b(config_path: Path, output: Path = OUTPUT, *, purpose: str = "pilot",
            budget_seconds: float = 60_000, workers: int = 1, resume: bool = False,
            root: Path = ROOT) -> dict:
    cases = [EpisodeConfig(**row) for row in json.loads(config_path.read_text())]
    if purpose == "final":
        # The batch runner's final gate also admits E5's evaluation seeds; E5b runs on the
        # fresh post-hoc evaluation seeds only.
        stale = sorted({case.seed for case in cases} - set(e5b_seeds(root)))
        if stale:
            raise ValueError(f"final E5b cases must use the post-hoc evaluation seeds; "
                             f"found {stale[:5]}")
    return run_batch(cases, output, purpose=purpose, budget_seconds=budget_seconds,
                     resume=resume, workers=workers, decisions=True, root=root)


# ---------------------------------------------------------------- statistics


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error), in input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def classify(verdicts: list[str]) -> str:
    """Overall gate outcome from per-cell win/tie/loss verdicts."""
    wins, losses = verdicts.count("win"), verdicts.count("loss")
    if verdicts and wins == len(verdicts):
        return "consistent win"
    if wins and losses:
        return "mixed"
    if wins:
        return "some wins"
    if losses:
        return "loss"
    return "tie"


def label(config: dict) -> str:
    condition = config.get("condition") or DEFAULT_CONDITION
    return config["policy"] if condition == DEFAULT_CONDITION else f"{config['policy']}@{condition}"


def _parse(value: str):
    if value in ("", None):
        return None
    if value in ("True", "False"):
        return value == "True"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


# Identifier and label columns stay text: a 16-hex case id can look like a number
# ("0123456789012345" would lose its leading zero, "1234e56789012345" would read as inf).
TEXT_COLUMNS = frozenset({"case_id", "id", "kind", "map_name", "policy", "policy_checkpoint",
                          "condition", "status", "error"})


def _read_csv(path: Path) -> list[dict]:
    if not path.exists() or not path.stat().st_size:
        return []
    with path.open(newline="") as stream:
        return [{key: (value or None) if key in TEXT_COLUMNS else _parse(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]


def _owners(trainings: list[dict]) -> dict[str, dict]:
    return {run["selected_checkpoint"]: run for manifest in trainings for run in manifest["runs"]
            if run.get("selected_checkpoint")}


def evaluation_tables(evaluation_output: Path, trainings: list[dict]) -> dict:
    """E5's summary/comparison tables for every E5b label, plus the paired seed means."""
    manifest = json.loads((evaluation_output / "manifest.json").read_text())
    owner = _owners(trainings)
    planned_seeds, parts = defaultdict(set), defaultdict(set)
    for case in manifest["cases"]:
        c = case["config"]
        cell = (c["map_name"], c["arrival_rate"], label(c))
        planned_seeds[cell].add(c["seed"])
        parts[cell].add(c["policy_checkpoint"] or "baseline")
    members, episodes, incomplete = defaultdict(dict), [], []
    for row in _read_csv(evaluation_output / "episodes.csv"):
        name = label(row)
        checkpoint = row["policy_checkpoint"]
        run = owner.get(checkpoint) if checkpoint else None
        if checkpoint and run is None:
            raise ValueError(f"evaluation checkpoint is absent from the training manifests: "
                             f"{checkpoint}")
        record = {**row, "map": row["map_name"], "evaluation_seed": row["seed"],
                  "policy": name, "base_policy": row["policy"],
                  "training_seed": run["training_seed"] if run else None}
        episodes.append(record)
        if not row.get("measurement_complete"):
            incomplete.append(record)
            continue
        for metric in REPORT_METRICS:
            value = row.get(metric)
            if value is not None and np.isfinite(value):
                key = (metric, row["map_name"], row["arrival_rate"], name, row["seed"])
                part = checkpoint or "baseline"
                if part in members[key]:
                    raise ValueError("duplicate evaluation member in a seed group")
                members[key][part] = float(value)
    averaged, summary, missing = {}, [], []
    for metric in REPORT_METRICS:
        for cell in sorted(planned_seeds):
            map_name, rate, name = cell
            valid = {}
            for seed in sorted(planned_seeds[cell]):
                values = members[(metric, map_name, rate, name, seed)]
                if set(values) != parts[cell]:
                    missing.append({"metric": metric, "map": map_name, "arrival_rate": rate,
                                    "policy": name, "evaluation_seed": seed,
                                    "missing_members": sorted(parts[cell] - set(values)),
                                    "reason": "missing, incomplete or undefined metric"})
                else:
                    valid[seed] = float(np.mean(list(values.values())))
            averaged[(metric, map_name, rate, name)] = valid
            summary.append({
                "metric": metric, "map": map_name, "arrival_rate": rate, "policy": name,
                "planned_seeds": len(planned_seeds[cell]), "n_seeds": len(valid),
                "training_members_per_seed": len(parts[cell]),
                "status": "complete" if len(valid) == len(planned_seeds[cell])
                else "incomplete_groups",
                "mean": float(np.mean(list(valid.values()))) if valid else None,
                "sd": float(np.std(list(valid.values()), ddof=1)) if len(valid) > 1 else None})
    comparisons = []
    for (metric, map_name, rate, name), by_seed in averaged.items():
        for reference in references(name, {k[3] for k in averaged if k[1:3] == (map_name, rate)}):
            seeds = planned_seeds[(map_name, rate, name)] | planned_seeds[(map_name, rate,
                                                                            reference)]
            ref = averaged[(metric, map_name, rate, reference)]
            shared = set(ref) & set(by_seed)
            dropped = sorted(seeds - shared)
            row = {"metric": metric, "map": map_name, "arrival_rate": rate, "treatment": name,
                   "reference": reference, "planned_seeds": len(seeds), "dropped_seeds": dropped,
                   "status": "incomplete_pairs" if dropped else "complete",
                   "n_pairs": len(shared)}
            if not dropped:  # never infer from selectively retained seeds
                row.update(paired_summary({s: ref[s] for s in shared},
                                          {s: by_seed[s] for s in shared}))
            comparisons.append(row)
    return {"episodes": episodes, "summary": summary, "comparisons": comparisons,
            "incomplete": incomplete, "missing_groups": missing}


def references(name: str, present: set[str]) -> list[str]:
    """Reference policies for one label within one map x load cell.

    Main-grid labels are compared with nearest and risk-aware greedy, as in E5
    (risk-aware is not compared with itself; nearest only with nothing), and the
    v2 learners also with the busy-robot Wait rule. A ``policy@condition`` label
    is compared with risk-aware greedy under ``hmm_risk`` and, for learners,
    with risk-aware greedy under the same condition.
    """
    policy, _, condition = name.partition("@")
    if condition:
        refs = [REFERENCE]
        if policy != REFERENCE:
            refs.append(f"{REFERENCE}@{condition}")
        return [r for r in refs if r in present]
    refs = []
    if name != "nearest":
        refs.append("nearest")
    if name not in ("nearest", REFERENCE):
        refs.append(REFERENCE)
    if name in V2_ALGORITHMS:
        refs.append("busy_robot_wait")
    return [r for r in refs if r in present]


def confirmatory_gate(comparisons: list[dict], winner: str,
                      loads: dict[str, tuple[tuple[str, float], ...]]) -> list[dict]:
    """Drop-18's confirmatory family: ``winner`` minus risk-aware greedy, backlog area.

    One row per map x load cell in the rule's order, with exactly
    :data:`GATE_COLUMNS`. Holm runs over every cell of the family; a cell
    without complete pairs enters with p = 1 and its outcome is ``incomplete``.
    """
    index = {(r["map"], r["arrival_rate"]): r for r in comparisons
             if r["metric"] == GATE_METRIC and r["treatment"] == winner
             and r["reference"] == REFERENCE}
    rows = []
    for map_name in ("small", *MAPS):
        for _name, rate in loads[map_name]:
            found = index.get((map_name, rate))
            complete = found is not None and found["status"] == "complete"
            low, high = (found["bootstrap_interval"] or (None, None)) if complete \
                else (None, None)
            rows.append({
                "map": map_name, "arrival_rate": rate, "policy": winner,
                "n_pairs": found["n_pairs"] if found else 0,
                "mean_difference": found["mean_difference"] if complete else None,
                "ci_low": low, "ci_high": high,
                # Lower backlog is better: a win is a seed where policy - risk_aware < 0.
                "wins": found["negative"] if complete else None,
                "losses": found["positive"] if complete else None,
                "ties": found["ties"] if complete else None,
                "sign_test_p": found["sign_test_p"] if complete else None,
            })
    adjusted = holm([1.0 if r["sign_test_p"] is None else r["sign_test_p"] for r in rows])
    for row, p_holm in zip(rows, adjusted, strict=True):
        if row["mean_difference"] is None:
            row.update(holm_p=None, outcome="incomplete")
            continue
        row["holm_p"] = p_holm
        row["outcome"] = ("win" if p_holm < ALPHA and row["mean_difference"] < 0
                          else "loss" if p_holm < ALPHA and row["mean_difference"] > 0
                          else "tie")
    return [{key: row[key] for key in GATE_COLUMNS} for row in rows]


def gate_summary(rows: list[dict], winner: str) -> dict:
    outcomes = [row["outcome"] for row in rows]
    wins = outcomes.count("win")
    return {
        "rule": GATE_RULE, "source": "drop-18 decision rule, fixed before any E5b run",
        "primary_metric": GATE_METRIC, "better": "lower", "reference": REFERENCE,
        "validation_winner": winner, "cells": rows, "family_size": len(rows),
        "wins": wins, "losses": outcomes.count("loss"), "ties": outcomes.count("tie"),
        "incomplete": outcomes.count("incomplete"),
        "most_cases": wins >= MOST_CASES,
        # The brief's gate vocabulary (section 8), from the same cell outcomes.
        "outcome": classify(outcomes),
        "outcome_vocabulary": "consistent win = every cell a win; some wins = wins and no "
                              "losses; mixed = wins and losses; loss = losses and no wins; "
                              "tie = neither",
    }


def descriptive_statistics(comparisons: list[dict], loads: dict, winner: str | None,
                           failures: dict) -> list[dict]:
    """Every comparison, unadjusted: interval, wins/losses/ties and the sign test.

    Wins count seeds where the treatment is better in the metric's direction.
    ``confirmatory`` marks the rows that the gate (:func:`confirmatory_gate`)
    adjusts; no other row carries a multiplicity correction.
    """
    load_names = {(m, rate): name for m, triple in loads.items() for name, rate in triple}
    out = []
    for row in comparisons:
        better = BETTER[row["metric"]]
        complete = row["status"] == "complete"
        low, high = (row["bootstrap_interval"] or (None, None)) if complete else (None, None)
        up, down = (row.get("positive"), row.get("negative"))
        cell = (row["map"], row["arrival_rate"])
        out.append({
            "metric": row["metric"], "better": better, "map": row["map"],
            "arrival_rate": row["arrival_rate"], "load": load_names.get(cell, ""),
            "treatment": row["treatment"], "reference": row["reference"],
            "status": row["status"], "n_pairs": row["n_pairs"],
            "mean_difference": row.get("mean_difference"), "ci_low": low, "ci_high": high,
            "wins": (up if better == "higher" else down) if complete else None,
            "losses": (down if better == "higher" else up) if complete else None,
            "ties": row.get("ties"), "sign_test_p": row.get("sign_test_p"),
            "confirmatory": bool(row["metric"] == GATE_METRIC and row["treatment"] == winner
                                 and row["reference"] == REFERENCE),
            "treatment_failed_cases": failures.get((*cell, row["treatment"]), 0),
            "reference_failed_cases": failures.get((*cell, row["reference"]), 0),
        })
    return out


# ---------------------------------------------------------------- decisions


def decision_rows(evaluation_output: Path, trainings: list[dict]) -> list[dict]:
    """One row per case: the recorded counters plus labels and a consistency check."""
    owner = _owners(trainings)
    episodes = {r["case_id"]: r for r in _read_csv(evaluation_output / "episodes.csv")}
    rows = []
    for row in _read_csv(evaluation_output / "decisions.csv"):
        episode = episodes[row["case_id"]]
        run = owner.get(row["policy_checkpoint"]) if row["policy_checkpoint"] else None
        recorded = row.get("ticks") is not None
        rows.append({
            **row, "policy": label(row), "base_policy": row["policy"],
            "training_seed": run["training_seed"] if run else None,
            # The recorder saw the same transitions as the runner (no replay).
            "replay_matches": bool(recorded and episode["total_reward"] is not None
                                   and abs(row["total_reward"] - episode["total_reward"]) < 1e-9
                                   and row["tasks_completed"] == episode["tasks_completed"]),
        })
    return rows


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def decision_summary(rows: list[dict]) -> list[dict]:
    """E5's ``decision_summary`` columns, small map, per label and load.

    Per-episode rates are averaged over complete episodes, as E5 averaged its
    replays: Wait rate and agreement with nearest greedy over assignable
    decisions; ``table_coverage`` (v1 tabular only) is E5's weak coverage, the
    share of assignable decisions where any valid action has a table entry.
    """
    groups = defaultdict(list)
    for row in rows:
        if row["map_name"] == "small":
            groups[(row["policy"], row["arrival_rate"])].append(row)
    table = []
    for (name, rate), members in sorted(groups.items()):
        complete = [m for m in members if m["status"] in ("complete", "horizon_reached")
                    and m.get("ticks") is not None]

        def mean(values):
            values = [v for v in values if v is not None]
            return float(np.mean(values)) if values else None

        table.append({
            "policy": name, "arrival_rate": rate, "episodes": len(members),
            "complete_episodes": len(complete),
            "wait_rate_when_assignable": mean(_rate(m["voluntary_waits"], m["assignable_decisions"])
                                              for m in complete),
            "agreement_with_nearest": mean(_rate(m["agree_nearest"], m["assignable_decisions"])
                                           for m in complete),
            "table_coverage": mean(_rate(m["tabular_any_coverage_assignable"],
                                         m["assignable_decisions"]) for m in complete)
            if name == "tabular" else None,
        })
    return table


def diagnostics_summary(rows: list[dict]) -> list[dict]:
    """drop-14's diagnostics summary (every map, label and load) for the E5b episodes.

    Complete episodes only, as :func:`m2_diagnostics.summarize` counts them: a timed-out
    episode's counters cover only part of the horizon.
    """
    usable = [r for r in rows if r.get("ticks") is not None
              and r["status"] in ("complete", "horizon_reached")]
    summary = summarize_decisions([{**r, "seed": r["seed"]} for r in usable])
    learned = {r["policy"] for r in usable if r["base_policy"] in ("tabular_v2",)}
    for row in summary:
        row["recorder_matches_episode"] = row.pop("replay_matches")
        members = [r for r in usable if (r["map_name"], r["arrival_rate"], r["policy"])
                   == (row["map_name"], row["arrival_rate"], row["policy"])]
        row["learned_decided_rate"] = _rate(sum(m["learned_decided"] for m in members),
                                            sum(m["real_choices"] for m in members))
        if row["policy"] in learned:
            real = sum(m["real_choices"] for m in members)
            row["v2_table_any_coverage_rate"] = _rate(
                sum(m["v2_table_any_coverage"] for m in members), real)
            row["v2_table_full_coverage_rate"] = _rate(
                sum(m["v2_table_full_coverage"] for m in members), real)
    return summary


# ---------------------------------------------------------------- report


def failure_table(evaluation_output: Path, trainings: list[dict]) -> tuple[list[dict], dict]:
    """Every case or training run that did not finish its measured horizon."""
    manifest = json.loads((evaluation_output / "manifest.json").read_text())
    episodes = {r["case_id"]: r for r in _read_csv(evaluation_output / "episodes.csv")}
    rows, counts = [], Counter()
    for case in manifest["cases"]:
        c = case["config"]
        complete = (case["status"] in ("complete", "horizon_reached")
                    and bool(episodes.get(case["id"], {}).get("measurement_complete")))
        if not complete:
            name = label(c)
            counts[(c["map_name"], c["arrival_rate"], name)] += 1
            rows.append({"kind": "evaluation_case", "id": case["id"], "map": c["map_name"],
                         "arrival_rate": c["arrival_rate"], "seed": c["seed"], "policy": name,
                         "policy_checkpoint": c["policy_checkpoint"], "status": case["status"],
                         "error": episodes.get(case["id"], {}).get("error"),
                         "attempts": len(case["attempts"])})
    for training in trainings:
        for run in training["runs"]:
            if run["status"] != "complete":
                rows.append({"kind": "training_run", "id": run["id"], "policy": run["algorithm"],
                             "status": run["status"], "attempts": len(run["attempts"])})
    return rows, counts


def check_report_inputs(manifest: dict, winner: str,
                        loads: dict[str, tuple[tuple[str, float], ...]]) -> None:
    """The winner file and the load selection must describe the evaluated case list.

    A regenerated ``validation_winner.json`` or ``selection.json`` would otherwise
    turn gate cells into silent ``incomplete`` rows.
    """
    configs = [case["config"] for case in manifest["cases"]]
    cells = {(c["map_name"], c["arrival_rate"]) for c in configs}
    planned = {(map_name, rate) for map_name, triple in loads.items() for _name, rate in triple}
    if cells != planned:
        raise ValueError(f"the load selection {sorted(planned)} differs from the evaluated "
                         f"cells {sorted(cells)}")
    evaluated = {c["policy"] for c in configs
                 if c["map_name"] != "small" and c["policy_checkpoint"]}
    if evaluated != {winner}:
        raise ValueError(f"validation_winner.json names {winner}, but the warehouse cases "
                         f"evaluate {sorted(evaluated)}")


def report(evaluation_output: Path = OUTPUT, *, root: Path = ROOT, plots: bool = True) -> dict:
    manifest = json.loads((evaluation_output / "manifest.json").read_text())
    chosen = json.loads(WINNER.read_text())
    winner = chosen["winner"]
    loads = e5b_loads()
    check_report_inputs(manifest, winner, loads)
    v1 = load_training(V1_TRAINING, V1_CONFIG)[1]
    v2 = [training for _config, training in v2_trainings(root).values()]
    trainings = [v1, *v2]
    destination = evaluation_output / "report"
    destination.mkdir(parents=True, exist_ok=True)
    tables = evaluation_tables(evaluation_output, trainings)
    for name in ("episodes", "summary", "comparisons", "incomplete", "missing_groups"):
        write_csv(destination / f"{name}.csv", tables[name])
    atomic_json(destination / "comparisons.json", tables["comparisons"])
    failures, counts = failure_table(evaluation_output, trainings)
    write_csv(destination / "failures.csv", failures)
    cells = confirmatory_gate(tables["comparisons"], winner, loads)
    write_csv(destination / "gate.csv", cells)
    statistics = descriptive_statistics(tables["comparisons"], loads, winner, counts)
    write_csv(destination / "descriptive_statistics.csv", statistics)
    rows = decision_rows(evaluation_output, trainings)
    write_csv(destination / "decision_summary.csv", decision_summary(rows))
    write_csv(destination / "decision_diagnostics_summary.csv", diagnostics_summary(rows))
    gate = gate_summary(cells, winner)
    gate.update({
        "failures": {"evaluation_cases": sum(r["kind"] == "evaluation_case" for r in failures),
                     "training_runs": sum(r["kind"] == "training_run" for r in failures),
                     # One seed group can miss several metrics: count each group once.
                     "missing_seed_groups": len({
                         (r["map"], r["arrival_rate"], r["policy"], r["evaluation_seed"])
                         for r in tables["missing_groups"]}),
                     "missing_seed_groups_gate_metric": sum(
                         r["metric"] == GATE_METRIC for r in tables["missing_groups"]),
                     "recorder_mismatches": sum(
                         not r["replay_matches"] for r in rows
                         if r["status"] in ("complete", "horizon_reached"))},
        "cases": len(manifest["cases"]),
        "validation_winner_file": str(WINNER.relative_to(ROOT)) if WINNER.is_relative_to(ROOT)
        else str(WINNER),
        "validation_winner_rule": chosen["rule"],
        "report_provenance": provenance([], root),
    })
    atomic_json(destination / "gate.json", gate)
    if plots:
        plot_differences(statistics, destination / "fig_m2_e5b_backlog_minus_risk_aware")
    return {"comparisons": len(tables["comparisons"]), "gate_cells": len(cells),
            "gate_outcome": gate["outcome"], "gate_wins": gate["wins"], **gate["failures"]}


def plot_differences(statistics: list[dict], output: Path) -> None:
    """Backlog area minus risk-aware greedy for every main-grid policy and cell."""
    from mapf_warehouse.experiments.plotting import plot_paired_differences

    rows = [r for r in statistics if r["metric"] == GATE_METRIC and r["status"] == "complete"
            and r["reference"] == REFERENCE and "@" not in r["treatment"]]
    order = {name: i for i, name in enumerate(
        ("prior_only", "busy_robot_wait", *V2_ALGORITHMS, *V1_ALGORITHMS, "nearest"))}
    rows.sort(key=lambda r: (r["map"] != "small", r["map"], r["arrival_rate"],
                             order.get(r["treatment"], 99)))
    summaries = {f"{r['map'].replace('warehouse-10-20-10-', 'wh-')} λ={r['arrival_rate']:g}: "
                 f"{r['treatment']}": {"mean_difference": r["mean_difference"],
                                       "bootstrap_interval": [r["ci_low"], r["ci_high"]],
                                       "n_pairs": r["n_pairs"]}
                 for r in rows}
    if summaries:
        plot_paired_differences(summaries, output,
                                metric="Backlog area minus risk-aware greedy (lower is better)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", type=Path, nargs="?", const=CASES,
                        help="write the E5b case list (default configs/experiments/...)")
    parser.add_argument("--run", type=Path, help="committed E5b case list to run")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--purpose", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--budget-seconds", type=float, default=60_000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.write:
        count, winner = write_cases(args.write)
        print(f"{count} cases -> {args.write}; validation winner {winner['winner']}")
    if args.run:
        manifest = run_e5b(args.run, args.output, purpose=args.purpose,
                           budget_seconds=args.budget_seconds, workers=args.workers,
                           resume=args.resume)
        statuses = Counter(case["status"] for case in manifest["cases"])
        print(json.dumps({"output": str(args.output), "statuses": statuses}))
    if args.report:
        print(json.dumps(report(args.output), indent=2))


if __name__ == "__main__":
    main()
