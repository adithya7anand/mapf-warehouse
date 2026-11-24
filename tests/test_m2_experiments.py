"""Drop 5 (M2 E4–E5) learner options, seed discipline, checkpoints and pipeline."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapf_warehouse.assignment.baselines import NearestRobotGreedy
from mapf_warehouse.assignment.dqn import DQNAgent, _AdamMLP
from mapf_warehouse.assignment.q_learning import TabularQLearning
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import M2Config, smoke_config
from mapf_warehouse.experiments.m2_eval import (
    evaluation_configs,
    run_evaluation,
    trained_policies,
    write_evaluation_config,
)
from mapf_warehouse.experiments.m2_report import (
    evaluation_tables,
    select_configurations,
    summarize_m2,
)
from mapf_warehouse.experiments.m2_train import (
    _check_final,
    make_learner,
    rollout,
    run_training,
    save_checkpoint,
)
from mapf_warehouse.experiments.runner import build_environment, build_policy

PROTOCOL = json.loads((ROOT / "configs/experiments/protocol.json").read_text())
HELD_OUT = set(PROTOCOL["seed_splits"]["evaluation"])


def small_environment(seed: int = 9000, rate: float = 0.3):
    config = EpisodeConfig(map_name="small", arrival_rate=rate, measurement_steps=40,
                           max_steps=40, seed=seed, risk_model_path=None)
    return build_environment(config)[0]


def assignable_context(environment):
    for _ in range(40):
        context = environment.decision_context()
        if len(context.valid_actions) > 1:
            return context
        environment.step(context.valid_actions[0])
    raise AssertionError("no assignable decision within 40 ticks")


def test_greedy_selection_does_not_advance_the_exploration_schedule() -> None:
    agent = DQNAgent(seed=1, hidden_size=8, epsilon_decay_steps=10)
    context = assignable_context(small_environment())
    for _ in range(5):
        agent.select_action(context, explore=False)
    assert agent.decisions == 0 and agent.epsilon == 1.0
    agent.select_action(context, explore=True)
    assert agent.decisions == 1 and agent.epsilon < 1.0


def test_reward_scale_is_training_only_and_positive() -> None:
    context = assignable_context(small_environment())
    assert DQNAgent(seed=1)._training_reward(-7.0, context, context, done=False) == -7.0
    scaled = DQNAgent(seed=1, reward_scale=0.1)
    assert scaled._training_reward(-7.0, context, context, done=False) == pytest.approx(-0.7)
    for bad in ({"reward_scale": 0.0}, {"huber_delta": -1.0}, {"gradient_clip_norm": 0.0}):
        with pytest.raises(ValueError):
            DQNAgent(seed=1, **bad)


def test_huber_gradient_halves_mse_inside_delta_and_clips_outside() -> None:
    network = _AdamMLP(3, 4, np.random.default_rng(0))
    inputs = np.asarray([[0.1, 0.2, 0.3]])
    prediction = float(network.predict(inputs)[0])
    small = np.asarray([prediction + 0.5])
    mse = network.gradients(inputs, small)
    huber = network.gradients(inputs, small, huber_delta=1.0)
    for a, b in zip(mse, huber, strict=True):
        np.testing.assert_allclose(b, a / 2)
    large = np.asarray([prediction + 100.0])
    clipped = network.gradients(inputs, large, huber_delta=1.0)
    unit = network.gradients(inputs, np.asarray([prediction + 1.0]), huber_delta=1.0)
    for a, b in zip(clipped, unit, strict=True):
        np.testing.assert_allclose(a, b)
    bounded = network.gradients(inputs, large, gradient_clip_norm=0.5)
    assert np.sqrt(sum(float(np.sum(g * g)) for g in bounded)) == pytest.approx(0.5)


def test_dqn_and_tabular_checkpoints_load_through_the_harness(tmp_path: Path) -> None:
    environment = small_environment()
    context = assignable_context(environment)
    tabular = TabularQLearning(seed=3)
    tabular.train_episode(small_environment(), seed=10000, max_steps=40)
    save_checkpoint(tabular, tmp_path / "q.json")
    loaded = build_policy(EpisodeConfig(policy="tabular", policy_checkpoint=str(tmp_path / "q.json")))
    assert loaded.q_values == tabular.q_values and tabular.q_values
    agent = DQNAgent(seed=4, hidden_size=8, reward_scale=0.1, huber_delta=1.0)
    save_checkpoint(agent, tmp_path / "dqn.npz")
    restored = build_policy(EpisodeConfig(policy="dqn", policy_checkpoint=str(tmp_path / "dqn.npz"),
                                          policy_hidden_size=8))
    assert restored.action_values(context) == agent.action_values(context)
    assert not list(tmp_path.glob("*.tmp*"))


def test_pre_drop5_checkpoint_still_loads() -> None:
    path = ROOT / "results/assignment_experiments/m2_d4_multiseed_reward_fix/dqn_seed101.npz"
    hidden = int(np.load(path)["hidden_size"])
    DQNAgent(hidden_size=hidden).load(path)


def test_config_seed_discipline_and_learner_validation() -> None:
    config = M2Config()
    assert set(config.training_seeds) <= set(PROTOCOL["seed_splits"]["training"])
    assert set(config.validation_seeds) <= set(PROTOCOL["seed_splits"]["validation"])
    assert set(config.evaluation_seeds) <= HELD_OUT
    seeds = {config.training_episode_seed(seed, episode)
             for seed in config.training_seeds for episode in range(200)}
    assert len(seeds) == 600 and not seeds & (HELD_OUT | set(config.validation_seeds))
    assert config.training_episode_seed(10000, 5) == config.training_episode_seed(10000, 5)
    assert [config.training_load(i)[0] for i in range(4)] == ["light", "heavy", "light", "heavy"]
    with pytest.raises(ValueError, match="disjoint"):
        M2Config(validation_seeds=(10000,))
    with pytest.raises(ValueError, match="unknown dqn hyperparameters"):
        M2Config(learners=({"name": "dqn", "algorithm": "dqn", "hyperparameters": {"lr": 1}},))
    # Smoke and tests must never run episodes on held-out seeds.
    assert not set(smoke_config().evaluation_seeds) & HELD_OUT


def test_learner_defaults_decay_exploration_over_half_of_training() -> None:
    config = replace(smoke_config(), episodes=4)
    steps = config.episodes * config.horizon // 2
    tabular = make_learner({"name": "t", "algorithm": "tabular", "hyperparameters": {}}, 1, config)
    assert tabular.epsilon_decay ** steps == pytest.approx(0.05)
    dqn = make_learner({"name": "d", "algorithm": "double_dqn", "hyperparameters": {}}, 1, config)
    assert dqn.epsilon_decay_steps == steps and dqn.double_dqn


def test_rollout_diagnostics_are_consistent() -> None:
    stats = rollout(NearestRobotGreedy(), small_environment(), 9000, 40,
                    reference=NearestRobotGreedy())
    assert stats["assignable"] > 0
    assert stats["agree"] == stats["assignable"] == stats["nearest_choice"]
    assert stats["waits_when_assignable"] == 0


def test_pilot_selection_rule_breaks_near_ties_toward_the_original() -> None:
    learners = [
        {"name": "dqn_original", "algorithm": "dqn", "hyperparameters": {}},
        {"name": "dqn_stable", "algorithm": "dqn",
         "hyperparameters": {"reward_scale": 0.1, "discount": 0.95}},
        {"name": "tabular_g95", "algorithm": "tabular", "hyperparameters": {"discount": 0.95}},
        {"name": "tabular_g99", "algorithm": "tabular", "hyperparameters": {"discount": 0.99}},
    ]
    manifest = {"config": {"learners": learners}, "runs": [
        {"learner": "dqn_original", "algorithm": "dqn", "selected_validation_mean_reward": -1005.0},
        {"learner": "dqn_stable", "algorithm": "dqn", "selected_validation_mean_reward": -1000.0},
        {"learner": "tabular_g95", "algorithm": "tabular", "selected_validation_mean_reward": -900.0},
        {"learner": "tabular_g99", "algorithm": "tabular", "selected_validation_mean_reward": -800.0},
    ]}
    chosen = {row["algorithm"]: row["selected"] for row in select_configurations(manifest)}
    # Within 1%: the original wins the DQN tie; a clear tabular winner is kept.
    assert chosen == {"dqn": "dqn_original", "tabular": "tabular_g99"}


def test_final_training_refuses_uncommitted_source() -> None:
    with pytest.raises(ValueError, match="approved local"):
        _check_final(M2Config(), {"source_dirty": True}, ROOT)


def test_budget_exhaustion_is_recorded_not_hidden(tmp_path: Path) -> None:
    config = replace(smoke_config(), budget_seconds=1e-9)
    manifest = run_training(config, tmp_path / "train", purpose="smoke")
    assert manifest["baseline_status"] == "budget_timeout"
    assert all(run["status"] == "not_run_budget" for run in manifest["runs"])


def test_smoke_pipeline_trains_evaluates_and_reports(tmp_path: Path) -> None:
    config = smoke_config()
    training = tmp_path / "train"
    manifest = run_training(config, training, purpose="smoke")
    assert [run["status"] for run in manifest["runs"]] == ["complete", "complete"]
    for run in manifest["runs"]:
        kept = list((training / run["attempts"][-1]["directory"]).glob("best-ep*"))
        assert [str(path.resolve()) for path in kept] == [run["selected_checkpoint"]]
        assert f"best-ep{run['selected_episode']:05d}" in run["selected_checkpoint"]
    available, missing = trained_policies(manifest)
    assert len(available) == 2 and not missing
    cases = evaluation_configs(config, manifest)
    # 2 maps x 1 load x 1 seed x (2 baselines + 2 learned).
    assert len(cases) == 8 and not {case.seed for case in cases} & HELD_OUT
    with pytest.raises(ValueError, match="different M2 configuration"):
        evaluation_configs(replace(config, episodes=3), manifest)
    assert write_evaluation_config(config, training, tmp_path / "cases.json") == 8
    evaluation = tmp_path / "evaluate"
    run_evaluation(cases, evaluation, purpose="smoke", budget_seconds=60)
    # Per-case logs are not committed; the report must work from episodes.csv alone.
    shutil.rmtree(evaluation / "cases")
    tables = evaluation_tables(evaluation, training)
    assert not tables["incomplete"]
    assert {row["treatment"] for row in tables["comparisons"]} == {"risk_aware", "tabular", "dqn"}
    assert all(row["n_pairs"] == 1 for row in tables["comparisons"]
               if row["metric"] != "mean_service_time_completed")
    assert all(row["metric"] == "mean_service_time_completed" for row in tables["missing_groups"])
    with pytest.raises(ValueError, match="local case logs"):
        run_evaluation(cases, evaluation, purpose="smoke", budget_seconds=60, resume=True)
    summary = summarize_m2(training, evaluation, plots=True)
    assert summary["incomplete_cases"] == 0
    assert (training / "report/fig_m2_learning_curves.png").exists()
    assert (evaluation / "report/decision_summary.csv").exists()


def test_feature_normalization_has_known_values_and_finite_transfer_inputs():
    from mapf_warehouse.assignment.dqn import encode_candidate, encode_global
    from mapf_warehouse.assignment.state import CandidateFeatures
    context = assignable_context(small_environment())
    context = replace(context, observation=replace(
        context.observation, global_features=(100, 200, 0, 14, 3, 1, 100, 0.3)))
    np.testing.assert_allclose(encode_global(context), [0.5, 0, 1, 0.75, 0.25, 1 / 3, 0.3], rtol=1e-6)
    np.testing.assert_allclose(encode_candidate(CandidateFeatures("r", 20, 10, 10)),
                               [0.5, 10 / 21, 0.5], rtol=1e-6)
    assert np.isfinite(encode_candidate(CandidateFeatures("r", 2000, 800, 10000))).all()
    with pytest.raises(ValueError, match="oracle"):
        M2Config(condition="oracle_system")


def test_huber_gradients_match_finite_differences():
    network = _AdamMLP(2, 3, np.random.default_rng(50))
    network.b1[:] = 1.0  # Keep the fixture away from a ReLU kink.
    x, y = np.asarray([[0.1, 0.2], [0.4, -0.1]]), np.asarray([0.2, -2.0])
    analytical = network.gradients(x, y, huber_delta=1)

    def loss():
        e = np.abs(network.predict(x) - y)
        return np.mean(np.where(e <= 1, 0.5 * e**2, e - 0.5))

    for parameter, derivative in zip(network._params, analytical, strict=True):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + 1e-5
            high = loss()
            parameter[index] = original - 1e-5
            low = loss()
            parameter[index] = original
            assert derivative[index] == pytest.approx((high - low) / 2e-5, abs=1e-7)


def test_validation_leaves_weights_replay_rng_and_schedule_unchanged():
    from mapf_warehouse.experiments.m2_train import Validator
    config = smoke_config()
    agent = DQNAgent(seed=10000, hidden_size=8)
    before = [p.copy() for p in agent.online_candidate._params + agent.online_wait._params]
    random_state = agent._action_rng.getstate()
    Validator(config).score(agent)
    after = agent.online_candidate._params + agent.online_wait._params
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    assert agent._action_rng.getstate() == random_state
    assert agent.decisions == agent.updates == 0 and len(agent.replay) == 0


def test_missing_checkpoint_cannot_silently_shrink_evaluation_grid():
    config = smoke_config()
    manifest = {"config": config.to_dict(), "runs": [
        {"learner": s["name"], "algorithm": s["algorithm"], "training_seed": 10000,
         "status": "training_timeout", "selected_checkpoint": None}
        for s in config.learners]}
    with pytest.raises(ValueError, match="missing training checkpoints"):
        evaluation_configs(config, manifest)


def test_nested_seed_means_require_all_repeats_and_compare_both_baselines(tmp_path):
    from mapf_warehouse.experiments.storage import write_csv
    training, evaluation = tmp_path / "train", tmp_path / "eval"
    training.mkdir(); evaluation.mkdir()
    config = replace(smoke_config(), training_seeds=(10000, 10001, 10002),
                     learners=({"name": "tabular", "algorithm": "tabular", "hyperparameters": {}},))
    runs = [{"learner": "tabular", "algorithm": "tabular", "training_seed": seed,
             "selected_checkpoint": f"q-{seed}.json"} for seed in config.training_seeds]
    (training / "manifest.json").write_text(json.dumps({"config": config.to_dict(), "runs": runs}))
    cases, rows = [], []
    for seed, offset in ((9001, 0), (9002, 2)):
        policies = [("nearest", None, 1 + offset), ("risk_aware", None, 2.5 + offset)]
        policies += [("tabular", r["selected_checkpoint"], i + 1 + offset) for i, r in enumerate(runs)]
        for policy, checkpoint, value in policies:
            case = {"map_name": "small", "arrival_rate": 0.2, "seed": seed,
                    "policy": policy, "policy_checkpoint": checkpoint}
            cases.append({"config": case})
            rows.append({**case, "measurement_complete": True, "status": "complete",
                         "throughput_per_tick": value, "measurement_backlog_area": value,
                         "mean_service_time_completed": value})
    (evaluation / "manifest.json").write_text(json.dumps({"cases": cases}))
    write_csv(evaluation / "episodes.csv", rows)
    complete = evaluation_tables(evaluation, training)
    comparisons = [r for r in complete["comparisons"] if r["treatment"] == "tabular"
                   and r["metric"] == "throughput_per_tick"]
    assert {r["reference"]: r["mean_difference"] for r in comparisons} == {"nearest": 1, "risk_aware": -0.5}
    # One missing training repeat invalidates that task-seed mean, rather than averaging two.
    rows[4]["measurement_complete"] = False
    write_csv(evaluation / "episodes.csv", rows)
    partial = evaluation_tables(evaluation, training)
    comparison = next(r for r in partial["comparisons"] if r["treatment"] == "tabular"
                      and r["reference"] == "nearest" and r["metric"] == "throughput_per_tick")
    assert comparison["status"] == "incomplete_pairs" and comparison["dropped_seeds"] == [9001]
    assert comparison["n_pairs"] == 1 and "bootstrap_interval" not in comparison


def test_diagnostic_deadlines_budget_and_resume_keep_failures(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m2_eval
    cases = [EpisodeConfig(map_name="small", seed=seed, policy="dqn", policy_checkpoint="unused.npz")
             for seed in (9001, 9002)]
    monkeypatch.setattr(m2_eval, "build_environment", lambda *a: (None, None, None))
    monkeypatch.setattr(m2_eval, "build_policy", lambda *a: None)

    def blocked(*args, **kwargs):
        while True:
            pass

    monkeypatch.setattr(m2_eval, "rollout", blocked)
    output = tmp_path / "diagnostics.json"
    rows = m2_eval.decision_diagnostics(cases, budget_seconds=0.002, output=output)
    assert [r["status"] for r in rows] == ["diagnostic_timeout", "not_run_budget"]
    assert m2_eval.decision_diagnostics(cases, budget_seconds=0.002, existing=rows) == rows


def test_training_resume_recovers_result_written_before_manifest_update(tmp_path, monkeypatch):
    from mapf_warehouse.experiments import m2_train
    config = smoke_config()
    output = tmp_path / "train"
    first = run_training(config, output, purpose="smoke")
    run = first["runs"][-1]
    result = json.loads((output / run["attempts"][-1]["directory"] / "result.json").read_text())
    first["spent_seconds"] -= result["runtime_seconds"]
    run["status"] = "running"
    (output / "manifest.json").write_text(json.dumps(first))
    monkeypatch.setattr(m2_train, "train_run", lambda *a, **k: pytest.fail("completed run retrained"))
    recovered = run_training(config, output, purpose="smoke", resume=True)
    assert all(r["status"] == "complete" and len(r["attempts"]) == 1 for r in recovered["runs"])
    assert recovered["runs"][-1]["selected_checkpoint"] == result["selected_checkpoint"]
