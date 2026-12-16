"""Independently audit frozen E5b evidence, without rerunning any experiment.

Recompute checkpoint selection, paired task-seed statistics and the Holm gate
from CSV records. Check provenance against the exact Git objects used to run
the experiments. This script does not import the experiment report generator.
"""

import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/paper/m2"
METRICS = ("total_reward", "measurement_backlog_area", "throughput_per_tick",
           "mean_service_time_completed")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"{label}: recorded {actual}, recomputed {expected}")


def require(condition, label):
    if not condition:
        raise ValueError(label)


@cache
def git_hash(commit, name):
    data = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
    return hashlib.sha256(data).hexdigest()


def provenance(record):
    require(record["source_dirty"] is False, "final run used uncommitted source")
    count = 0
    for kind in ("source_sha256", "input_sha256"):
        for name, expected in record[kind].items():
            require(git_hash(record["git_commit"], name) == expected,
                    f"{kind}: {name} differs from recorded source commit")
            count += 1
    return count


def main():
    hashes, checkpoint_scores = 0, {}
    for directory in sorted((BASE / "train-v2").glob("train-*")):
        manifest = json.loads((directory / "manifest.json").read_text())
        hashes += provenance(manifest["provenance"])
        config = manifest["config"]
        require(config["training_seeds"] == [10000, 10001, 10002], "training seed plan changed")
        scores = []
        for run in manifest["runs"]:
            require(run["status"] == "complete", f"unfinished training: {run['id']}")
            attempt = directory / run["attempts"][-1]["directory"]
            training = read(attempt / "training.csv")
            validation = read(attempt / "validation.csv")
            require(len(training) == config["episodes"], f"short training: {run['id']}")
            require(len(validation) == 20, f"checkpoint count: {run['id']}")
            best = max(validation, key=lambda row: float(row["validation_mean_reward"]))
            require(int(best["episode"]) == run["selected_episode"],
                    f"checkpoint was not selected by validation: {run['id']}")
            score = float(best["validation_mean_reward"])
            close(run["selected_validation_mean_reward"], score, run["id"])
            require((ROOT / run["selected_checkpoint"]).is_file(), "selected checkpoint missing")
            scores.append(score)
        require(len(scores) == 3, "missing training repeat")
        checkpoint_scores[config["learners"][0]["algorithm"]] = (np.mean(scores), min(scores))
    require(len(checkpoint_scores) == 4, "four final learners required")
    winner = min(checkpoint_scores, key=lambda name: (
        -checkpoint_scores[name][0], -checkpoint_scores[name][1], name))
    selected = json.loads((BASE / "train-v2/validation_winner.json").read_text())
    require(selected["winner"] == winner, "wrong validation winner")

    directory = BASE / "e5b-v1"
    manifest = json.loads((directory / "manifest.json").read_text())
    hashes += provenance(manifest["provenance"])
    episodes = read(directory / "episodes.csv")
    require(len(episodes) == len(manifest["cases"]) == 2870, "E5b case count")
    require(all(c["status"] in ("complete", "horizon_reached") for c in manifest["cases"]),
            "manifest contains unfinished or failed cases")
    require(len({r["case_id"] for r in episodes}) == len(episodes), "duplicate episode")
    planned = {c["id"]: c["config"] for c in manifest["cases"]}
    require(set(planned) == {r["case_id"] for r in episodes}, "episode/case identity mismatch")
    groups = defaultdict(list)
    traces = defaultdict(set)
    for row in episodes:
        require(row["status"] in ("complete", "horizon_reached")
                and row["measurement_complete"] == "True", f"incomplete case {row['case_id']}")
        config = planned[row["case_id"]]
        for key in ("map_name", "policy", "policy_checkpoint", "condition", "seed", "arrival_rate"):
            expected = "" if config[key] is None else str(config[key])
            require(row[key] == expected, f"episode metadata differs: {key}")
        label = row["policy"] + ("@" + row["condition"] if row["condition"] != "hmm_risk" else "")
        key = (row["map_name"], float(row["arrival_rate"]), label, int(row["seed"]))
        groups[key].append(row)
        traces[(key[0], key[1], key[3])].add((row["arrival_trace_sha256"],
                                            row["hidden_trace_sha256"]))
    require(all(len(v) == 1 for v in traces.values()), "paired workload/hidden traces differ")
    for (map_name, rate, policy, seed), members in groups.items():
        expected = 1 if policy.split("@")[0] in (
            "nearest", "risk_aware", "prior_only", "busy_robot_wait") else 3
        require(len(members) == expected, "incomplete training-repeat group")
        if policy == "prior_only":
            reference = groups[(map_name, rate, "risk_aware", seed)][0]
            for metric in METRICS:
                require(members[0][metric] == reference[metric], "prior-only control differs")

    averaged = defaultdict(dict)
    for (map_name, rate, policy, seed), members in groups.items():
        for metric in METRICS:
            values = [float(r[metric]) for r in members if r[metric] != ""]
            if len(values) == len(members):
                averaged[(metric, map_name, rate, policy)][seed] = float(np.mean(values))
    for row in read(directory / "report/summary.csv"):
        key = (row["metric"], row["map"], float(row["arrival_rate"]), row["policy"])
        values = list(averaged[key].values())
        require(int(row["n_seeds"]) == len(values), "summary denominator differs")
        if values:
            close(row["mean"], np.mean(values), "summary mean")
        if len(values) > 1:
            close(row["sd"], np.std(values, ddof=1), "summary SD")

    recomputed, comparison_count = {}, 0
    for row in read(directory / "report/comparisons.csv"):
        prefix = (row["metric"], row["map"], float(row["arrival_rate"]))
        treatment, reference = averaged[(*prefix, row["treatment"])], averaged[(*prefix, row["reference"])]
        seeds = sorted(set(treatment) & set(reference))
        require(len(seeds) == int(row["n_pairs"]), "paired denominator differs")
        if row["status"] != "complete":
            require(not row["mean_difference"], "incomplete comparison reports inference")
            continue
        differences = np.array([treatment[s] - reference[s] for s in seeds])
        close(row["mean_difference"], differences.mean(), "paired mean")
        positive, negative = int(sum(differences > 0)), int(sum(differences < 0))
        ties = len(seeds) - positive - negative
        require([int(row[k]) for k in ("positive", "negative", "ties")]
                == [positive, negative, ties], "sign counts differ")
        n = positive + negative
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)
        close(row["sign_test_p"], p, "exact sign test")
        rng = np.random.default_rng(int(row["bootstrap_seed"]))
        samples = differences[rng.integers(0, len(seeds), (int(row["resamples"]), len(seeds)))].mean(1)
        bounds = np.quantile(samples, [0.025, 0.975])
        require(np.allclose(json.loads(row["bootstrap_interval"]), bounds, rtol=1e-10, atol=1e-8),
                "bootstrap interval differs")
        if row["metric"] == "measurement_backlog_area" and row["treatment"] == winner \
                and row["reference"] == "risk_aware":
            recomputed[(row["map"], float(row["arrival_rate"]))] = (differences.mean(), p)
        comparison_count += 1
    gate = read(directory / "report/gate.csv")
    require(len(gate) == len(recomputed) == 9, "confirmatory family incomplete")
    raw = [recomputed[(r["map"], float(r["arrival_rate"]))][1] for r in gate]
    adjusted, running = [0.0] * 9, 0.0
    for rank, index in enumerate(sorted(range(9), key=lambda i: raw[i])):
        running = max(running, min(1.0, (9 - rank) * raw[index]))
        adjusted[index] = running
    outcomes = []
    for row, p in zip(gate, adjusted, strict=True):
        mean, raw_p = recomputed[(row["map"], float(row["arrival_rate"]))]
        close(row["holm_p"], p, "Holm adjustment")
        close(row["sign_test_p"], raw_p, "gate sign test")
        close(row["mean_difference"], mean, "gate mean")
        outcome = "win" if p < 0.05 and mean < 0 else "loss" if p < 0.05 and mean > 0 else "tie"
        require(row["outcome"] == outcome, "gate classification differs")
        outcomes.append(outcome)
    gate_record = json.loads((directory / "report/gate.json").read_text())
    hashes += provenance(gate_record["report_provenance"])
    require(gate_record["validation_winner"] == winner and gate_record["family_size"] == 9
            and gate_record["cases"] == len(episodes), "gate metadata differs")
    for name in ("win", "loss", "tie"):
        key = {"win": "wins", "loss": "losses", "tie": "ties"}[name]
        require(gate_record[key] == outcomes.count(name), "gate aggregate differs")
    require(gate_record["most_cases"] == (outcomes.count("win") >= 5), "most-cases gate differs")
    require(gate_record["incomplete"] == 0, "incomplete confirmatory gate")
    for key in ("evaluation_cases", "training_runs", "missing_seed_groups_gate_metric",
                "recorder_mismatches"):
        require(gate_record["failures"][key] == 0, f"reported failures: {key}")
    by_id = {r["case_id"]: r for r in episodes}
    decisions = read(directory / "decisions.csv")
    require(len(decisions) == len(episodes), "duplicate or missing decision records")
    require({r["case_id"] for r in decisions} == set(by_id), "decision records missing")
    for row in decisions:
        for metric in ("total_reward", "tasks_completed"):
            close(row[metric], by_id[row["case_id"]][metric], "decision recorder")
    print(json.dumps({"status": "passed", "training_runs": 12, "evaluation_cases": len(episodes),
                      "verified_hashes": hashes, "recomputed_comparisons": comparison_count,
                      "validation_winner": winner, "gate_wins": outcomes.count("win"),
                      "gate_losses": outcomes.count("loss"), "gate_ties": outcomes.count("tie")},
                     indent=2))


if __name__ == "__main__":
    main()
