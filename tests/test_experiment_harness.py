"""Independent metric fixtures, replay checks, deadlines and resumable CLI runs."""

import json
import subprocess
import sys
from dataclasses import replace
from time import monotonic

import pytest

from mapf_warehouse.assignment import (
    AssignAction,
    TaskAssignmentEnvironment,
    WaitAction,
)
from mapf_warehouse.experiments.analysis import compare_results
from mapf_warehouse.experiments.config import CONDITIONS, ROOT, EpisodeConfig
from mapf_warehouse.experiments.profiles import PROFILES, profile_configs
from mapf_warehouse.experiments.runner import (
    build_environment,
    run_episode,
    summarize_episode,
)
from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import run_batch
from mapf_warehouse.models import Warehouse
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline
from mapf_warehouse.simulation.task_generator import PickupDeliveryTask


def tiny(**kwargs):
    return replace(EpisodeConfig(), fleet_size=2, measurement_steps=12, max_steps=12,
                   window_size=4, arrival_rate=0.5, **kwargs)


def deterministic_part(result):
    return {
        k: v for k, v in result["metrics"].items()
        if "seconds" not in k and "time_seconds" not in k
    }


def test_replay_and_exogenous_streams_match_across_risk_conditions():
    results = [run_episode(tiny(condition=c)) for c in CONDITIONS]
    assert deterministic_part(results[1]) == deterministic_part(run_episode(tiny()))
    for result in results[1:]:
        assert [t["arrival_sha256"] for t in result["ticks"]] == [
            t["arrival_sha256"] for t in results[0]["ticks"]]
        assert [t["hidden_state_sha256"] for t in result["ticks"]] == [
            t["hidden_state_sha256"] for t in results[0]["ticks"]]
    assert len(set(tiny().streams().values())) == 6
    assert results[0]["metrics"]["tasks_generated"] > 0


def test_oracle_visibility_is_explicit_and_does_not_affect_hmm_inputs():
    environments = [build_environment(tiny(condition=c)) for c in CONDITIONS]
    for env, _, _ in environments:
        env.step(WaitAction())
    p = (0, 0)
    for _, sim, _ in environments[1:]:
        assert sim.last_observations == environments[0][1].last_observations
    none, hmm, planner, system, assignment_only, planning_only = [row[0] for row in environments]
    assert assignment_only.risk_at(p) == hmm.risk_at(p)
    assert assignment_only.planning_risk_at(p) == 0
    assert planning_only.risk_at(p) == 0
    assert planning_only.planning_risk_at(p) == hmm.planning_risk_at(p)
    assert none.risk_at(p) == none.planning_risk_at(p) == 0
    assert hmm.risk_at(p) == planner.risk_at(p)
    assert system.risk_at(p) == system.planning_risk_at(p) == planner.planning_risk_at(p)
    assert not hasattr(system.observation(), "hidden_states")


def test_fixed_horizon_metrics_and_censored_completed_service_times():
    config = EpisodeConfig(warmup_steps=2, measurement_steps=3, drain_steps=2)
    ticks = []
    for tick in range(1, 8):
        ticks.append({
            "tick": tick, "reward": -2, "unfinished_count": 2,
            "planning_time_seconds": 0.25, "planner_called": True, "planning_failed": False,
            "movement_delays": 1, "blocked_move_attempts": 0, "execution_conflicts": 2,
            "committed_vertex_collisions": 0, "committed_edge_swap_collisions": 0,
            "stall_event": tick == 3, "stalled_robot_count": 2 if tick >= 3 else 0,
            "segments": 10, "eligible_segments": 4, "sensor_reports": 3,
            "scored_segments": 0, "correct_segments": 0, "log_loss_sum": 0, "brier_sum": 0,
            "max_no_progress_streak": tick,
        })
    tasks = [
        {"arrival_tick": 1, "completed_tick": 3},
        {"arrival_tick": 3, "completed_tick": 5},
        {"arrival_tick": 4, "completed_tick": 7},
        {"arrival_tick": 5, "completed_tick": None},
    ]
    metrics = summarize_episode(config, ticks, tasks, "drain_cap", 1.0)
    assert metrics["throughput_per_tick"] == 2 / 3
    assert metrics["cohort_completion_fraction"] == 1 / 3
    assert metrics["mean_service_time_completed"] == metrics["p95_service_time_completed"] == 2
    assert metrics["tasks_completed"] == 3 and metrics["tasks_remaining"] == 1
    assert metrics["measurement_backlog_area"] == 6
    assert metrics["mean_planning_seconds_per_step"] == 0.25
    assert metrics["eligibility_rate"] == 0.4 and metrics["report_rate_when_eligible"] == 0.75
    assert metrics["measurement_stall_event"] == 1
    assert metrics["measurement_stalled_robot_count"] == 6
    partial = summarize_episode(config, ticks[:3], tasks[:1], "step_cap", 1.0)
    assert partial["throughput_per_tick"] is None and partial["hit_step_cap"]


def test_stall_and_cap_metrics_survive_full_episode():
    blocked = tiny(initial=(0, 0, 1), transition=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                   stall_threshold=2)
    result = run_episode(blocked)
    assert result["metrics"]["episode_stall_events"] > 0
    assert result["metrics"]["measurement_blocked_move_attempts"] > 0
    assert result["metrics"]["measurement_committed_vertex_collisions"] == 0
    capped = run_episode(replace(tiny(), max_steps=3))
    assert capped["metrics"]["hit_step_cap"] and not capped["metrics"]["measurement_complete"]


@pytest.mark.parametrize("inner,outer,expected", [(0.01, 1.0, "inner"), (1.0, 0.01, "outer")])
def test_nested_deadlines_interrupt_search_and_restore_timers(inner, outer, expected):
    with pytest.raises(DeadlineExceeded) as caught, deadline(outer, "outer"), deadline(inner, "inner"):
        while True:
            pass
    assert caught.value.kind == expected
    with deadline(0.2, "new"):
        assert 1 + 1 == 2


def test_planner_timeout_is_distinct_from_episode_timeout(monkeypatch):
    def blocked(*args, **kwargs):
        while True:
            pass
    monkeypatch.setattr("mapf_warehouse.assignment.environment.plan_whca_window", blocked)
    result = run_episode(tiny(planning_timeout_seconds=0.01))
    assert result["metrics"]["status"] == "planning_timeout"
    assert not result["metrics"]["measurement_complete"]
    monkeypatch.setattr("mapf_warehouse.experiments.runner.build_environment", blocked)
    result = run_episode(tiny(episode_timeout_seconds=0.01))
    assert result["metrics"]["status"] == "episode_timeout"


def test_commit_interval_and_goal_change_replanning():
    env = TaskAssignmentEnvironment(
        Warehouse(1, 6, set()), {"a": (0, 0)}, arrival_rate=0, arrival_horizon=1,
        candidate_count=1, rolling_planner="whca_star", rolling_window=4, rolling_commit_steps=3,
    )
    env._generator.generate = lambda tick: [PickupDeliveryTask("t", (0, 3), (0, 5), 1)]
    env.step(WaitAction())
    assert env.step(AssignAction("a")).info["planner_called"]
    assert not env.step(WaitAction()).info["planner_called"]
    assert not env.step(WaitAction()).info["planner_called"]
    assert env.step(WaitAction()).info["planner_called"]  # pickup -> delivery target
    assert env.step(WaitAction()).done


def test_blocked_move_invalidates_cached_commit():
    env = TaskAssignmentEnvironment(
        Warehouse(1, 5, set()), {"a": (0, 0)}, arrival_rate=0, arrival_horizon=1,
        candidate_count=1, rolling_planner="whca_star", rolling_window=4, rolling_commit_steps=3,
        true_state_at=lambda _p: "BLOCKED",
    )
    env._generator.generate = lambda tick: [PickupDeliveryTask("t", (0, 3), (0, 4), 1)]
    env.step(WaitAction())
    assert env.step(AssignAction("a")).info["planner_called"]
    assert env.step(WaitAction()).info["planner_called"]


def test_paired_statistics_known_sign_test_ties_and_reproducibility():
    baseline = dict.fromkeys(range(5), 0)
    summary = paired_summary(baseline, dict.fromkeys(range(5), 1), resamples=500)
    assert summary["sign_test_p"] == 0.0625
    assert summary["bootstrap_interval"] == [1, 1]
    assert paired_summary(baseline, baseline)["sign_test_p"] == 1
    assert paired_summary({0: 0}, {0: 3})["bootstrap_interval"] is None
    data = {k: v for k, v in enumerate([1, 2, 0, -1, 4])}
    assert paired_summary(baseline, data) == paired_summary(baseline, data)
    with pytest.raises(ValueError, match="identical"):
        paired_summary({0: 1}, {1: 1})
    with pytest.raises(ValueError, match="finite"):
        paired_summary({0: 1}, {0: float("nan")})


def test_analysis_never_silently_discards_timed_out_pairs():
    first = run_episode(tiny(condition="no_risk"))
    second = {"config": tiny().to_dict(), "metrics": {"status": "episode_timeout"}}
    comparison = compare_results([first, second], dimension="condition", reference="no_risk")[0]
    assert comparison["status"] == "incomplete_pairs" and comparison["unusable_seeds"] == [9000]
    assert "bootstrap_interval" not in comparison


def test_manifest_resume_is_idempotent_and_checks_source(tmp_path):
    configs = [tiny()]
    output = tmp_path / "batch"
    original = run_batch(configs, output)
    result_path = next(output.rglob("result.json"))
    original_bytes = result_path.read_bytes()
    resumed = run_batch(configs, output, resume=True)
    assert resumed["cases"] == original["cases"]
    assert result_path.read_bytes() == original_bytes
    with pytest.raises(FileExistsError):
        run_batch(configs, output)
    with pytest.raises(ValueError, match="config"):
        run_batch([replace(tiny(), seed=9001)], output, resume=True)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["provenance"]["source_sha256"]["sentinel"] = "changed"
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source_sha256"):
        run_batch(configs, output, resume=True)


def test_interrupted_attempt_is_retained_on_resume(tmp_path):
    output = tmp_path / "interrupted"
    run_batch([tiny()], output)
    manifest = json.loads((output / "manifest.json").read_text())
    case = manifest["cases"][0]
    case["status"] = case["attempts"][-1]["status"] = "running"
    # Emulate an interrupted process without a committed result, but with a journal.
    result = output / case["attempts"][-1]["directory"] / "result.json"
    result.rename(result.with_name("interrupted-result.json"))
    (output / "manifest.json").write_text(json.dumps(manifest))
    resumed = run_batch([tiny()], output, resume=True)
    attempts = resumed["cases"][0]["attempts"]
    assert len(attempts) == 2 and attempts[0]["status"] == "interrupted"
    assert (output / attempts[0]["directory"] / "events.jsonl").is_file()


def test_budget_records_remaining_cases_instead_of_dropping_them(tmp_path):
    manifest = run_batch([tiny(), replace(tiny(), seed=9001)], tmp_path / "budget",
                         budget_seconds=0.000001)
    assert len(manifest["cases"]) == 2
    assert manifest["cases"][0]["status"] == "budget_timeout"
    assert manifest["cases"][1]["status"] == "not_run_budget"


def test_result_written_before_interruption_is_recovered_without_rerun(tmp_path):
    output = tmp_path / "recover-result"
    run_batch([tiny()], output)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["cases"][0]["status"] = "running"
    (output / "manifest.json").write_text(json.dumps(manifest))
    resumed = run_batch([tiny()], output, resume=True)
    assert len(resumed["cases"][0]["attempts"]) == 1
    assert resumed["cases"][0]["status"] == "horizon_reached"


def test_final_mode_rejects_uncommitted_work_before_creating_output(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import storage
    original = storage.provenance

    def dirty(*args):
        return {**original(*args), "source_dirty": True}

    monkeypatch.setattr(storage, "provenance", dirty)
    output = tmp_path / "final"
    with pytest.raises(ValueError, match="committed"):
        run_batch([tiny()], output, purpose="final")
    assert not output.exists()


@pytest.mark.parametrize("policy_name", ["dqn", "double_dqn"])
def test_learned_checkpoints_evaluate_without_changing_weights(policy_name, tmp_path):
    from mapf_warehouse.assignment import DoubleDQNAgent, DQNAgent
    checkpoint = tmp_path / "weights.npz"
    cls = DQNAgent if policy_name == "dqn" else DoubleDQNAgent
    cls(hidden_size=8, seed=10).save(checkpoint)
    initial = checkpoint.read_bytes()
    result = run_episode(tiny(policy=policy_name, policy_checkpoint=str(checkpoint),
                              policy_hidden_size=8))
    assert result["metrics"]["measurement_complete"]
    assert checkpoint.read_bytes() == initial


@pytest.mark.parametrize("name", PROFILES)
def test_every_registered_experiment_smoke_finishes_under_30_seconds(name, tmp_path):
    started = monotonic()
    run = subprocess.run([sys.executable, "-m", "mapf_warehouse.experiments", name,
                          "--smoke", "--output", str(tmp_path / name)],
                         check=False, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr + run.stdout
    manifest = json.loads((tmp_path / name / "manifest.json").read_text())
    assert len(manifest["cases"]) == len(profile_configs(name, smoke=True))
    assert monotonic() - started < 30


@pytest.mark.parametrize("changes", [
    {"commit_steps": 9}, {"arrival_rate": float("nan")}, {"measurement_steps": 0},
    {"planning_timeout_seconds": -1}, {"seed": True}, {"policy": "dqn"},
    {"initial": (0, 0, 0)}, {"ecbs_weight": 0.5},
])
def test_invalid_configs_fail_early(changes):
    with pytest.raises(ValueError):
        EpisodeConfig(**changes)


def test_config_roundtrips_json():
    config = tiny()
    assert EpisodeConfig(**json.loads(json.dumps(config.to_dict()))) == config
