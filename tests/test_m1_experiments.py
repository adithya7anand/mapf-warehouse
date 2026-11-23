"""Independent probability references and end-to-end E1–E3 safeguards."""

import json
import subprocess
import sys
from dataclasses import replace
from itertools import product
from math import log
from time import monotonic

import numpy as np
import pytest

from mapf_warehouse.experiments.config import MAPS, ROOT
from mapf_warehouse.experiments.m1_config import M1Config, smoke_config
from mapf_warehouse.experiments.m1_data import patrol_eligibility, simulate_log
from mapf_warehouse.experiments.m1_metrics import (
    log_likelihood,
    predictions,
    score_predictions,
)
from mapf_warehouse.experiments.m1_report import summarize_m1
from mapf_warehouse.experiments.m1_study import (
    fit_case,
    jobs_for,
    parameter_errors,
    permutation_error,
    run_study,
)
from mapf_warehouse.probabilistic.hmm import HMMModel, canonicalize_states
from mapf_warehouse.probabilistic.robustness import with_emission_noise


def test_time_zero_uses_initial_prior_and_missing_observation_predicts_later():
    model = HMMModel(initial=(0.9, 0.05, 0.05))
    observed = np.array([[0], [-1], [1]])
    posterior = list(predictions(observed, model, "known_hmm"))
    expected = np.asarray(model.initial) * np.asarray(model.emission)[:, 0]
    expected /= expected.sum()
    assert posterior[0][0] == pytest.approx(expected)
    assert posterior[1][0] == pytest.approx(expected @ np.asarray(model.transition))
    held = list(predictions(observed, model, "last_observation"))
    assert held[0] == pytest.approx(held[1])
    assert next(predictions(np.array([[-1]]), model, "known_hmm"))[0] == pytest.approx(model.initial)


def test_forward_likelihood_and_filter_match_exhaustive_latent_paths():
    model = HMMModel()
    observed = np.array([[0], [-1], [2]])
    probability, terminal = 0.0, np.zeros(3)
    for states in product(range(3), repeat=3):
        value = model.initial[states[0]] * model.emission[states[0]][0]
        value *= model.transition[states[0]][states[1]]
        value *= model.transition[states[1]][states[2]] * model.emission[states[2]][2]
        probability += value
        terminal[states[-1]] += value
    assert log_likelihood(observed, model) == pytest.approx(log(probability))
    assert list(predictions(observed, model, "known_hmm"))[-1][0] == pytest.approx(terminal / probability)


def test_calibration_and_scores_against_hand_computation():
    states = np.array([[0, 1]])
    probs = [np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1]])]
    score = score_predictions(states, probs, bins=2)
    assert score["accuracy"] == 0.5
    assert score["log_loss"] == pytest.approx(-(log(0.8) + log(0.3)) / 2)
    assert score["brier"] == pytest.approx((0.06 + 0.86) / 2)
    assert score["ece"] == pytest.approx(0.2)
    assert score["risk_ece"] == pytest.approx(0.2)
    perfect = score_predictions(np.array([[0, 1, 2]]), [np.eye(3)])
    assert perfect["accuracy"] == 1 and perfect["brier"] == perfect["ece"] == 0
    assert sum(r["count"] for r in perfect["calibration"] if r["kind"] == "top_label") == 3


def test_noise_changes_reports_but_not_hidden_states_and_missingness_is_nested():
    base = simulate_log(HMMModel(), 42, 60, 8, stream="unit")
    noisy = simulate_log(with_emission_noise(HMMModel(), 1), 42, 60, 8, stream="unit")
    assert np.array_equal(base.states, noisy.states)
    assert not np.array_equal(base.reports, noisy.reports)
    assert np.all((base.observed(0.75) >= 0) <= (base.observed(0.25) >= 0))
    assert base.hashes() == simulate_log(HMMModel(), 42, 60, 8, stream="unit").hashes()


def test_patrol_fleet_and_radius_are_nested_and_do_not_change_robot_motion():
    small, trace = patrol_eligibility(MAPS[0], 9000, 20, 4, 0)
    larger_radius, second_trace = patrol_eligibility(MAPS[0], 9000, 20, 4, 2)
    larger_fleet, _ = patrol_eligibility(MAPS[0], 9000, 20, 8, 2)
    assert trace == second_trace
    assert np.all(small <= larger_radius) and np.all(larger_radius <= larger_fleet)


def test_emission_order_recovers_a_known_permutation_and_rejects_ambiguity():
    truth = HMMModel()
    order = [2, 0, 1]
    permuted = HMMModel(initial=tuple(truth.initial[i] for i in order),
                         transition=tuple(tuple(truth.transition[i][j] for j in order) for i in order),
                         emission=tuple(truth.emission[i] for i in order))
    assert canonicalize_states(permuted) == truth
    assert permutation_error(permuted, truth) == pytest.approx(0)
    assert all(v == 0 for v in parameter_errors(truth, truth).values())
    with pytest.raises(ValueError, match="Ambiguous"):
        canonicalize_states(with_emission_noise(truth, 1))


def test_hidden_labels_cannot_change_fitting_or_selection(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m1_study
    config = smoke_config()
    job = jobs_for(config, final=False)[0]["parameters"]
    (tmp_path / "logs").mkdir()
    first = fit_case(config, job, tmp_path)
    original = m1_study.simulate_log

    def scrambled(*args, **kwargs):
        log = original(*args, **kwargs)
        log.states[:] = (log.states + 1) % 3
        return log

    monkeypatch.setattr(m1_study, "simulate_log", scrambled)
    second = fit_case(config, job, tmp_path)
    assert first["raw_model"] == second["raw_model"]
    assert first["validation_log_likelihood"] == second["validation_log_likelihood"]
    assert first["training_observation_hashes"] == second["training_observation_hashes"]


def test_study_resume_preserves_results_and_marks_missing_models(tmp_path):
    config = smoke_config()
    output = tmp_path / "m1"
    manifest = run_study(config, output, purpose="smoke")
    before = {p: p.read_bytes() for p in output.glob("cases/*/attempt-*.json")}
    resumed = run_study(config, output, purpose="smoke", resume=True)
    assert manifest["jobs"] == resumed["jobs"]
    assert all(p.read_bytes() == data for p, data in before.items())
    report = summarize_m1(output)
    assert report["planned_jobs"] == 6 and not report["held_out_evaluation"]
    with pytest.raises(ValueError, match="config"):
        run_study(replace(config, max_iterations=3), output, purpose="smoke", resume=True)
    with pytest.raises(FileExistsError):
        run_study(config, output, purpose="smoke")


def test_failed_emission_order_keeps_baselines_without_substitution(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m1_study

    def invalid(_model):
        raise ValueError("ambiguous")

    monkeypatch.setattr(m1_study, "canonicalize_states", invalid)
    output = tmp_path / "unavailable"
    run_study(smoke_config(), output, purpose="smoke")
    report = summarize_m1(output)
    assert report["fitting"]["emission_order_valid"] == 0
    assert all(r["usable_seeds"] == 0 for r in report["means"] if r["estimator"] == "learned_hmm")
    assert all(r["usable_seeds"] == 1 for r in report["means"] if r["estimator"] == "known_hmm")


def test_fit_timeout_and_budget_are_retained(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m1_study

    def blocked(*args, **kwargs):
        while True:
            pass

    monkeypatch.setattr(m1_study, "fit_baum_welch", blocked)
    config = replace(smoke_config(), fit_timeout_seconds=0.005, budget_seconds=0.012)
    manifest = run_study(config, tmp_path / "timeout", purpose="smoke")
    assert manifest["jobs"][0]["status"] == "timeout"
    assert any(case["status"] == "not_run_budget" for case in manifest["jobs"])


def test_final_evaluation_requires_commit_and_pilots_do_not_consume_test_seeds(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m1_study
    original = m1_study.provenance
    monkeypatch.setattr(m1_study, "provenance", lambda *args: {**original(*args), "source_dirty": True})
    with pytest.raises(ValueError, match="approved local"):
        run_study(smoke_config(), tmp_path / "final", purpose="final")
    assert not (tmp_path / "final").exists()
    jobs = jobs_for(M1Config(), final=False)
    assert len(jobs) == 245
    assert {j["parameters"]["seed"] for j in jobs if j["parameters"]["kind"] == "score"} == set(range(9000, 9005))


def test_m1_cli_smoke_exercises_all_three_studies_under_30_seconds(tmp_path):
    started = monotonic()
    output = tmp_path / "cli"
    result = subprocess.run([sys.executable, "-m", "mapf_warehouse.experiments", "m1", "--smoke",
                             "--output", str(output)], cwd=ROOT, capture_output=True, text=True,
                            check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert {j["parameters"]["study"] for j in manifest["jobs"]} == {"E1", "E2", "E3"}
    assert monotonic() - started < 30


@pytest.mark.parametrize("values", [
    {"training_seeds": (9000,)}, {"evaluation_seeds": (9000,)}, {"noise_levels": (0, 2)},
    {"fleets": (0,)}, {"report_radii": (-1,)}, {"training_length": True},
    {"budget_seconds": float("nan")}, {"max_iterations": 0},
])
def test_m1_config_rejects_invalid_or_leaking_design(values):
    with pytest.raises(ValueError):
        M1Config(**values)


def test_integer_noise_values_share_the_map_transfer_model_key():
    config = replace(smoke_config(), noise_levels=(0,))
    jobs = jobs_for(config, final=False)
    fitted = next(j["parameters"] for j in jobs if j["parameters"]["kind"] == "fit")
    mapped = next(j["parameters"] for j in jobs if j["parameters"]["study"] == "E3")
    assert str(fitted["noise"]) == str(mapped["noise"])
