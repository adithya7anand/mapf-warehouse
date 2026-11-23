"""Regenerate the Drop 3 pilot summary and diagnostic figure from saved results."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from mapf_warehouse.experiments.analysis import compare_results
from mapf_warehouse.experiments.plotting import plot_paired_differences
from mapf_warehouse.experiments.storage import atomic_json, batch_results

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/paper/drop03"
OUTPUT = BASE / "summary"


def main():
    names = ("load-pilot", "capacity-pilot", "historical-check", "map-probe")
    manifests = {name: json.loads((BASE / name / "manifest.json").read_text()) for name in names}
    results = {name: batch_results(BASE / name, manifests[name]) for name in names}
    capacity = results["capacity-pilot"]
    durations = [r["metrics"]["episode_wall_seconds"] for r in capacity]
    paired = compare_results(capacity, dimension="arrival_rate", reference=0.005)
    with (ROOT / "results/end_to_end_step7/per_episode.csv").open() as stream:
        old = list(csv.DictReader(stream))
    legacy = []
    for result in results["historical-check"]:
        config, metrics = result["config"], result["metrics"]
        reference = next(r for r in old if r["map"] == config["map_name"]
                         and int(r["seed"]) == config["seed"] and r["condition"] == config["condition"])
        keys = ("steps", "tasks_generated", "tasks_completed", "tasks_remaining", "total_reward")
        legacy.append({"condition": config["condition"], "seed": config["seed"],
                       "historical": {k: float(reference[k]) for k in keys},
                       "current": {k: metrics[k] for k in keys},
                       "identical_counts": all(float(reference[k]) == metrics[k] for k in keys)})
    summary = {
        "purpose": "Validation-only timing and workload pilot; not a hypothesis test or final evidence",
        "held_out_evaluation_cases_run": 0,
        "pilot_cases": sum(len(m["cases"]) for m in manifests.values()),
        "runner_seconds": sum(m["runner_seconds"] for m in manifests.values()),
        "capacity_episode_seconds_mean": float(np.mean(durations)),
        "capacity_episode_seconds_p95": float(np.quantile(durations, 0.95)),
        "projected_120_case_seconds_at_mean": float(np.mean(durations) * 120),
        "projected_120_case_seconds_twice_p95": float(np.quantile(durations, 0.95) * 240),
        "projection_limit": "Measured WHCA*/HMM pilots; other conditions may cost more. Batch cap remains 7200 seconds.",
        "capacity": [{"map": r["config"]["map_name"], "seed": r["config"]["seed"],
                      "arrival_rate": r["config"]["arrival_rate"],
                      **{k: r["metrics"][k] for k in ("measurement_arrivals", "measurement_completions",
                                                       "measurement_backlog", "episode_stall_events")}}
                     for r in capacity],
        "historical_comparison": legacy,
        "paired_load_diagnostics": paired,
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": {name: hashlib.sha256((BASE / name / "manifest.json").read_bytes()).hexdigest()
                            for name in names},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / "summary.json", summary)
    plot_paired_differences(
        {f"Warehouse {r['group']['map_name'][-1]} (pilot)": r for r in paired if r["status"] == "ok"},
        OUTPUT / "load_throughput_difference", metric="Tasks / tick, higher load vs lower load",
    )
    print(json.dumps({k: summary[k] for k in ("pilot_cases", "runner_seconds",
                     "projected_120_case_seconds_at_mean", "projected_120_case_seconds_twice_p95",
                     "historical_comparison")}, indent=2))


if __name__ == "__main__":
    main()
