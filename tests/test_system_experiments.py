"""E9 independent numerical references, nested repeats and archive contracts."""

import json
import subprocess
import sys
from dataclasses import replace

import pytest

from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import run_episode
from mapf_warehouse.experiments.storage import run_batch
from mapf_warehouse.experiments.system_report import (
    analyze,
    read_records,
    summarize_system,
)
from mapf_warehouse.experiments.system_study import system_configs


def record(seed, condition="hmm_risk", value=1, **overrides):
    config = replace(EpisodeConfig(seed=seed, condition=condition), **overrides).to_dict()
    return {"config": config, "metrics": {
        "status": "horizon_reached", "measurement_complete": True,
        "throughput_per_tick": value, "mean_service_time_completed": None,
        "arrival_trace_sha256": "tasks", "hidden_trace_sha256": "hidden",
    }}


def test_primary_grid_and_frozen_checkpoints():
    primary = system_configs("primary", tuple(range(20000, 20010)))
    secondary = system_configs("secondary", (20005, 20006))
    assert len(primary) == 120 and len(secondary) == 36
    assert {c.seed for c in primary} == set(range(20000, 20010))
    assert {c.map_name for c in primary} == {c.map_name for c in secondary}
    assert {c.arrival_rate for c in primary} == {0.005, 0.05}
    assert {c.arrival_rate for c in secondary} == {0.05}
    assert {c.arrival_horizon for c in primary + secondary} == {700}
    assert all(c.max_steps >= c.arrival_horizon for c in primary + secondary)
    dqn = [c for c in secondary if c.policy == "dqn"]
    assert len(dqn) == 12 and len({c.policy_checkpoint for c in dqn}) == 3
    assert all((ROOT / c.policy_checkpoint).is_file() for c in dqn)
    for name, cases in (("e9_system", primary), ("e9_secondary", secondary)):
        assert json.loads((ROOT / f"configs/experiments/{name}.json").read_text()) == [
            c.to_dict() for c in cases]


def test_paired_differences_have_known_seed_unit():
    rows = [record(seed, condition, value) for seed in (1, 2, 3)
            for condition, value in (("no_risk", seed), ("hmm_risk", seed + 2),
                                     ("oracle_system", seed - 1))]
    report = analyze(rows, "primary")
    paired = next(r for r in report["paired"] if r["reference"] == "no_risk"
                  and r["treatment"] == "hmm_risk" and r["metric"] == "throughput_per_tick")
    assert paired["mean_difference"] == 2
    assert paired["bootstrap_interval"] == [2, 2] and paired["n_pairs"] == 3
    assert all(r["status"] == "ok" for r in report["matching"])


def test_dqn_averages_training_repeats_not_pseudoreplicates():
    rows = [record(seed, value=2) for seed in (1, 2)]
    rows += [record(seed, value=value, policy="dqn", policy_checkpoint=f"{train}.npz")
             for seed in (1, 2) for train, value in enumerate((1, 3, 8))]
    report = analyze(rows, "secondary")
    comparison = next(r for r in report["paired"] if r["metric"] == "throughput_per_tick")
    assert comparison["n_pairs"] == 2 and comparison["mean_difference"] == 2
    rows.pop()
    comparison = next(r for r in analyze(rows, "secondary")["paired"]
                      if r["metric"] == "throughput_per_tick")
    assert comparison["unusable_seeds"] == [2] and comparison["n_pairs"] == 1
    assert comparison["bootstrap_interval"] is None


def test_duplicate_checkpoint_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        analyze([record(1), record(1)], "primary")


def test_failures_and_undefined_service_means_are_not_zero_filled():
    rows = [record(seed, condition) for seed in (1, 2)
            for condition in ("no_risk", "hmm_risk", "oracle_system")]
    rows[0]["metrics"].update(measurement_complete=False, status="episode_timeout")
    rows[1]["metrics"]["mean_service_time_completed"] = 5.0
    report = analyze(rows, "primary")
    pairs = [r for r in report["paired"] if r["reference"] == "no_risk"
             and r["treatment"] == "hmm_risk"]
    throughput = next(r for r in pairs if r["metric"] == "throughput_per_tick")
    service = next(r for r in pairs if r["metric"] == "mean_service_time_completed")
    assert throughput["unusable_seeds"] == [1]
    assert service["unusable_seeds"] == [1, 2] and "mean_difference" not in service
    assert report["matching"][0]["status"] == "incomplete"


def test_exogenous_mismatch_is_visible():
    rows = [record(1, "no_risk"), record(1)]
    rows[1]["metrics"]["hidden_trace_sha256"] = "different"
    assert analyze(rows, "primary")["matching"][0]["status"] == "mismatch"
    partial = record(1, "oracle_system")
    partial["metrics"].update(measurement_complete=False, status="episode_timeout")
    assert analyze([*rows, partial], "primary")["matching"][0]["status"] == "mismatch"


def test_new_summary_hashes_and_backlog_conservation():
    result = run_episode(EpisodeConfig(measurement_steps=12, max_steps=12, arrival_rate=0.5,
                                      warmup_steps=0, fleet_size=2))
    m = result["metrics"]
    assert len(m["arrival_trace_sha256"]) == len(m["hidden_trace_sha256"]) == 64
    assert m["measurement_backlog_growth"] == m["measurement_backlog"]
    assert m["measurement_backlog_growth_per_tick"] == m["measurement_backlog"] / 12


def test_report_regenerates_without_case_logs(tmp_path):
    from shutil import rmtree

    configs = [EpisodeConfig(measurement_steps=6, max_steps=6, fleet_size=2, condition=c)
               for c in ("no_risk", "hmm_risk", "oracle_system")]
    output = tmp_path / "batch"
    run_batch(configs, output, purpose="smoke", budget_seconds=20)
    report = summarize_system(output, plots=False)
    before = {p.name: p.read_bytes() for p in report.iterdir()}
    rmtree(output / "cases")
    summarize_system(output, plots=False)
    assert before == {p.name: p.read_bytes() for p in report.iterdir()}
    manifest, rows = read_records(output)
    assert len(rows) == len(manifest["cases"]) == 3


def test_e9_cli_smoke(tmp_path):
    output = tmp_path / "smoke"
    result = subprocess.run([sys.executable, "-m", "mapf_warehouse.experiments", "e9",
                             "--smoke", "--plot", "--output", str(output)],
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert (output / "report/fig_e9_primary.png").is_file()
