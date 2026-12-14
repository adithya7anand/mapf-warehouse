"""Drop-15: v2 retraining configs, the busy-robot runner policy, decision recording inside
episodes, parallel training and batches, the E5b case list, validation winner and gate
statistics. No test touches the reserved evaluation seeds."""

import json
from pathlib import Path

import pytest

from mapf_warehouse.experiments.config import MAPS, ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import V2_ALGORITHMS, M2Config
from mapf_warehouse.experiments.runner import (
    build_environment,
    build_policy,
    run_episode,
)

RISK_MODEL = "results/hmm_segment_learning_m1_c3/learned_model.json"
CHECK_SEEDS = (41010, 41011)  # protocol validation_check seeds, never evaluation seeds
WALL = {"episode_wall_seconds", "mean_planning_seconds_per_step",
        "measurement_planning_time_seconds"}


def _case(policy: str, seed: int = CHECK_SEEDS[0], rate: float = 0.25, **extra) -> EpisodeConfig:
    return EpisodeConfig(map_name="small", policy=policy, seed=seed, arrival_rate=rate,
                         warmup_steps=10, measurement_steps=90, max_steps=100,
                         risk_model_path=RISK_MODEL, **extra)


def _same_metrics(a: dict, b: dict) -> bool:
    return {k: v for k, v in a.items() if k not in WALL} == \
        {k: v for k, v in b.items() if k not in WALL}


# ---------------------------------------------------------------- configs


def test_train_v2_configs_give_equal_checkpoints_and_simulator_budgets():
    study = M2Config(**json.loads((ROOT / "configs/experiments/m2_study.json").read_text()))
    protocol = json.loads((ROOT / "configs/experiments/protocol.json").read_text())
    simulations = set()
    for learner in V2_ALGORITHMS:
        path = ROOT / f"configs/experiments/m2_train_v2_{learner}.json"
        data = json.loads(path.read_text())
        config = M2Config(**data)
        assert config.to_dict() == data  # final mode needs an exact committed match
        assert [spec["algorithm"] for spec in config.learners] == [learner]
        assert config.training_seeds == (10000, 10001, 10002)
        assert set(config.validation_seeds) == set(protocol["post_hoc_seed_splits"]["validation"])
        assert set(config.evaluation_seeds) == set(protocol["post_hoc_seed_splits"]["evaluation"])
        assert config.loads == (("light", 0.08), ("heavy", 0.22))
        assert config.episodes // config.validation_every == 20
        assert config.episode_config("small", 0.2, 1) == study.episode_config("small", 0.2, 1)
        # One ES episode is an antithetic pair: two simulations of the same scenario.
        simulations.add(config.episodes * (2 if learner == "es_v2" else 1))
        # Three parallel runs fit in the budget with their full allowance.
        assert config.budget_seconds >= 3 * config.run_timeout_seconds + 60
    assert simulations == {1000}


# ---------------------------------------------------------------- busy-robot runner policy


def test_busy_robot_wait_rule_is_a_runner_policy_with_rich_context():
    from mapf_warehouse.assignment import BusyRobotWaitRule, WaitAction
    from mapf_warehouse.experiments.m2_headroom import BusyRobotWaitRule as Headroom

    assert Headroom is BusyRobotWaitRule  # the headroom study's rule, unchanged
    config = _case("busy_robot_wait", rate=0.3)
    environment, _, _ = build_environment(config)
    assert environment.rich_context
    policy = build_policy(config)
    assert isinstance(policy, BusyRobotWaitRule) and policy.risk_weight == 5.0
    metrics = run_episode(config)["metrics"]
    assert metrics["status"] == "horizon_reached" and metrics["measurement_complete"]
    # The same rule driven by hand gives the same episode.
    environment.reset(seed=config.seed)
    rule, total, waits = BusyRobotWaitRule(5.0), 0.0, 0
    for _ in range(config.max_steps):
        context = environment.decision_context()
        action = rule.select_action(context)
        waits += isinstance(action, WaitAction) and bool(context.candidates)
        total += environment.step(action).reward
    assert total == metrics["total_reward"]


# ---------------------------------------------------------------- decisions inside episodes


@pytest.mark.parametrize("policy", ["risk_aware", "nearest", "prior_only", "busy_robot_wait"])
def test_recorded_decisions_change_nothing_and_equal_a_replay(policy):
    from mapf_warehouse.experiments.m2_diagnostics import diagnose_case

    config = _case(policy, seed=CHECK_SEEDS[1])
    plain = run_episode(config)
    recorded = run_episode(config, decisions=True)
    assert _same_metrics(plain["metrics"], recorded["metrics"])
    assert plain["ticks"][-1]["unfinished_count"] == recorded["ticks"][-1]["unfinished_count"]
    replay = diagnose_case(config)
    counts = recorded["decisions"]
    assert counts["total_reward"] == recorded["metrics"]["total_reward"]
    assert counts["tasks_completed"] == recorded["metrics"]["tasks_completed"]
    for key, value in counts.items():
        assert replay[key] == value, key
    if policy == "busy_robot_wait":
        assert counts["voluntary_waits"] > 0 and counts["busy_sooner"] >= counts["voluntary_waits"]
    else:
        assert counts["voluntary_waits"] == 0


# ---------------------------------------------------------------- parallel runners


def test_parallel_batch_equals_sequential_and_writes_decisions(tmp_path: Path):
    import csv

    from mapf_warehouse.experiments.storage import run_batch

    configs = [_case(p, seed=s) for p in ("risk_aware", "busy_robot_wait") for s in CHECK_SEEDS]
    serial = run_batch(configs, tmp_path / "serial", decisions=True)
    parallel = run_batch(configs, tmp_path / "parallel", decisions=True, workers=2,
                         budget_seconds=4 * 700)
    assert parallel["workers"] == 2 and parallel["decisions"] and serial["decisions"]
    for name in ("serial", "parallel"):
        assert (tmp_path / name / "decisions.csv").exists()

    def rows(name, file):
        with (tmp_path / name / file).open(newline="") as stream:
            return {r["case_id"]: r for r in csv.DictReader(stream)}

    for file in ("episodes.csv", "decisions.csv"):
        a, b = rows("serial", file), rows("parallel", file)
        assert a.keys() == b.keys() == {c["id"] for c in serial["cases"]}
        for case_id in a:
            assert {k: v for k, v in a[case_id].items() if k not in WALL} == \
                {k: v for k, v in b[case_id].items() if k not in WALL}
    assert {c["status"] for c in parallel["cases"]} == {"horizon_reached"}
    with pytest.raises(ValueError, match="decision recording"):
        run_batch(configs, tmp_path / "serial", resume=True)


def test_parallel_batch_never_starts_a_case_it_cannot_reserve(tmp_path: Path):
    from mapf_warehouse.experiments.storage import (
        PARALLEL_RESERVE_MARGIN_SECONDS,
        run_batch,
    )

    configs = [_case("risk_aware", seed=s, episode_timeout_seconds=100.0) for s in CHECK_SEEDS]
    need = 100.0 + PARALLEL_RESERVE_MARGIN_SECONDS
    manifest = run_batch(configs, tmp_path / "tight", workers=2, budget_seconds=need - 1)
    assert [c["status"] for c in manifest["cases"]] == ["not_run_budget"] * 2
    # One allowance fits: the cases run one after the other, never cut short.
    manifest = run_batch(configs, tmp_path / "one", workers=2, budget_seconds=need + 1)
    assert [c["status"] for c in manifest["cases"]] == ["horizon_reached"] * 2


def test_parallel_training_equals_sequential_training(tmp_path: Path):
    import hashlib

    from mapf_warehouse.experiments.m2_train import run_training

    config = M2Config(
        training_seeds=(10000, 10001), validation_seeds=(41000,), evaluation_seeds=(41010,),
        loads=(("light", 0.08), ("heavy", 0.22)), warmup_steps=5, measurement_steps=40,
        episodes=4, validation_every=2,
        learners=({"name": "es_v2", "algorithm": "es_v2", "hyperparameters": {"population": 2}},
                  {"name": "dqn_v2", "algorithm": "dqn_v2", "hyperparameters": {
                      "hidden_size": 8, "batch_size": 4, "replay_capacity": 64,
                      "learning_starts": 8, "value_warmup_episodes": 1}}),
        run_timeout_seconds=120, budget_seconds=2000, episode_timeout_seconds=30)
    manifests = {w: run_training(config, tmp_path / f"w{w}", workers=w) for w in (1, 3)}

    def digest(workers):
        out = []
        for run in manifests[workers]["runs"]:
            directory = tmp_path / f"w{workers}" / run["attempts"][-1]["directory"]
            files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in directory.iterdir() if p.name.startswith(("best", "final"))}
            out.append((run["id"], run["status"], run["selected_episode"],
                        run["selected_validation_mean_reward"], files,
                        (directory / "validation.csv").read_text()))
        return out

    assert digest(1) == digest(3)
    assert manifests[3]["workers"] == 3
    assert all(run["status"] == "complete" for run in manifests[3]["runs"])


# ---------------------------------------------------------------- validation winner and cases


def _training(algorithm: str, scores: dict[int, float | None], *, status="complete",
              episodes: int = 1000) -> tuple[M2Config, dict]:
    hyper = {"population": 8} if algorithm == "es_v2" else {}
    config = M2Config(training_seeds=tuple(scores), validation_seeds=(41000,),
                      evaluation_seeds=(43000,), episodes=episodes, validation_every=50,
                      learners=({"name": algorithm, "algorithm": algorithm,
                                 "hyperparameters": hyper},))
    suffix = ".json" if algorithm in ("tabular", "tabular_v2") else ".npz"
    runs = [{"id": f"{algorithm}-{seed}", "learner": algorithm, "algorithm": algorithm,
             "training_seed": seed, "status": status if score is not None else "error",
             "attempts": [], "hidden_size": 32, "selected_episode": 100,
             "selected_validation_mean_reward": score,
             "selected_checkpoint": f"results/x/train-{algorithm}/runs/{algorithm}-{seed}/"
                                    f"attempt-001/best-ep00100{suffix}" if score is not None
             else None}
            for seed, score in scores.items()]
    return config, {"config": config.to_dict(), "runs": runs,
                    "baseline_validation_mean_reward": {"nearest": -2100.0,
                                                        "risk_aware": -2000.0}}


def test_validation_winner_uses_validation_scores_of_complete_learners_only(tmp_path: Path):
    from mapf_warehouse.experiments.m2_e5b import validation_winner

    seeds = (10000, 10001, 10002)
    trainings = {
        "tabular_v2": _training("tabular_v2", dict(zip(seeds, (-2500.0, -2600.0, -2400.0)))),
        "dqn_v2": _training("dqn_v2", dict(zip(seeds, (-1900.0, -1950.0, -1700.0)))),
        "double_dqn_v2": _training("double_dqn_v2", dict(zip(seeds, (-1600.0, None, -1600.0)))),
        "es_v2": _training("es_v2", dict(zip(seeds, (-1800.0, -1800.0, -1800.0)))),
    }
    winner = validation_winner(trainings, tmp_path)
    assert winner["winner"] == "es_v2" and winner["runner_up"] == "dqn_v2"
    assert winner["margin_over_runner_up"] == pytest.approx(50.0)  # -1800 vs -1850
    rows = {r["learner"]: r for r in winner["learners"]}
    assert not rows["double_dqn_v2"]["eligible"]  # a failed run disqualifies, never drops
    assert rows["es_v2"]["mean_minus_risk_aware"] == pytest.approx(200.0)
    assert winner["validation_seeds"] == [41000]
    # Equal means: the better worst seed wins.
    trainings["dqn_v2"] = _training("dqn_v2", dict(zip(seeds, (-1700.0, -1900.0, -1800.0))))
    assert validation_winner(trainings, tmp_path)["winner"] == "es_v2"


def test_e5b_case_list_is_explicit_and_complete():
    from mapf_warehouse.experiments.m2_e5b import (
        EPISODE_TIMEOUT_SECONDS,
        e5b_cases,
        e5b_loads,
        e5b_seeds,
        label,
    )

    seeds3 = {10000: -1.0, 10001: -1.0, 10002: -1.0}
    study = M2Config(**json.loads((ROOT / "configs/experiments/m2_study.json").read_text()))
    v1_runs = [run for algorithm in ("tabular", "dqn", "double_dqn")
               for run in _training(algorithm, seeds3)[1]["runs"]]
    v1 = (study, {"runs": v1_runs})
    v2 = {name: (M2Config(**json.loads(
        (ROOT / f"configs/experiments/m2_train_v2_{name}.json").read_text())),
        _training(name, seeds3)[1]) for name in V2_ALGORITHMS}
    loads, seeds = e5b_loads(), e5b_seeds()
    assert [rate for _, rate in loads["small"]] == [0.08, 0.2, 0.22]
    assert all([rate for _, rate in loads[m]] == [0.005, 0.01, 0.05] for m in MAPS)
    assert seeds == tuple(range(43000, 43030))
    cases = e5b_cases(v1, v2, "es_v2", loads=loads, seeds=seeds)
    assert len({json.dumps(c.to_dict(), sort_keys=True) for c in cases}) == len(cases) == 2870
    assert all(c.episode_timeout_seconds == EPISODE_TIMEOUT_SECONDS for c in cases)
    small = [c for c in cases if c.map_name == "small"]
    assert {c.seed for c in small} == set(seeds) and len(small) == 30 * 3 * 25
    names = {label(c.to_dict()) for c in small}
    assert names == {"nearest", "risk_aware", "prior_only", "busy_robot_wait", "tabular", "dqn",
                     "double_dqn", *V2_ALGORITHMS}
    assert sum(c.policy == "es_v2" for c in small) == 30 * 3 * 3
    for map_name in MAPS:
        mapped = [c for c in cases if c.map_name == map_name]
        assert {c.seed for c in mapped} == set(seeds[:10])
        assert {c.policy for c in mapped} == {"nearest", "risk_aware", "prior_only",
                                              "busy_robot_wait", "es_v2"}
        conditions = {(c.arrival_rate, label(c.to_dict())) for c in mapped
                      if c.condition != "hmm_risk"}
        assert conditions == {(0.01, f"risk_aware@{c}") for c in
                              ("no_risk", "hmm_assignment", "hmm_planner", "oracle_system")} | \
            {(0.01, f"es_v2@{c}") for c in ("no_risk", "oracle_system")}
        assert len(mapped) == 310
    reference = study.episode_config("small", 0.2, 43000)
    for case in small[:25]:
        assert case.warmup_steps == reference.warmup_steps == 100
        assert case.max_steps == 700 and case.planner == "whca_star"
        assert case.risk_model_path == RISK_MODEL


# ---------------------------------------------------------------- statistics and report


def test_holm_and_gate_classification():
    from mapf_warehouse.experiments.m2_e5b import classify, holm

    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5]) == [0.5] and holm([0.9, 0.9]) == [1.0, 1.0]
    assert classify(["win"] * 3) == "consistent win"
    assert classify(["win", "tie"]) == "some wins"
    assert classify(["win", "loss"]) == "mixed"
    assert classify(["tie", "loss"]) == "loss"
    assert classify(["tie", "tie"]) == "tie"


def _gate_comparison(map_name, rate, differences, *, policy="es_v2", metric=None,
                     reference="risk_aware"):
    from mapf_warehouse.experiments.m2_e5b import GATE_METRIC
    from mapf_warehouse.experiments.statistics import paired_summary

    reference_values = dict.fromkeys(range(len(differences)), 100.0)
    treatment = {seed: 100.0 + d for seed, d in enumerate(differences)}
    return {"metric": metric or GATE_METRIC, "map": map_name, "arrival_rate": rate,
            "treatment": policy, "reference": reference, "status": "complete",
            **paired_summary(reference_values, treatment)}


def test_confirmatory_gate_follows_the_fixed_rule():
    from mapf_warehouse.experiments.m2_e5b import (
        GATE_COLUMNS,
        confirmatory_gate,
        gate_summary,
        holm,
    )

    loads = {"small": (("light", 0.08), ("near_capacity", 0.2), ("heavy", 0.22)),
             MAPS[0]: (("light", 0.005), ("near_capacity", 0.01), ("heavy", 0.05)),
             MAPS[1]: (("light", 0.005), ("near_capacity", 0.01), ("heavy", 0.05))}
    better = [-5.0] * 30  # 30 of 30 seeds lower backlog: sign test p = 2 / 2**30
    worse = [5.0] * 10  # 10 of 10 seeds higher backlog: p = 2 / 2**10
    flat = [0.0] * 10
    comparisons = [
        _gate_comparison("small", 0.08, better), _gate_comparison("small", 0.2, better),
        _gate_comparison("small", 0.22, [-1.0, 1.0] * 15),
        _gate_comparison(MAPS[0], 0.005, worse), _gate_comparison(MAPS[0], 0.01, flat),
        _gate_comparison(MAPS[0], 0.05, [-5.0] * 10),
        _gate_comparison(MAPS[1], 0.005, [-5.0] * 9 + [5.0]),
        _gate_comparison(MAPS[1], 0.01, [-5.0] * 10),
        # Not in the family: another learner, another metric, another reference.
        _gate_comparison("small", 0.08, worse, policy="dqn_v2"),
        _gate_comparison("small", 0.08, worse, metric="total_reward"),
        _gate_comparison("small", 0.08, worse, reference="busy_robot_wait"),
    ]
    # Map 2 heavy is missing on purpose: incomplete, p = 1, the family stays 9.
    rows = confirmatory_gate(comparisons, "es_v2", loads)
    assert [tuple(r) for r in rows] == [GATE_COLUMNS] * 9
    assert [(r["map"], r["arrival_rate"]) for r in rows] == [
        ("small", 0.08), ("small", 0.2), ("small", 0.22),
        (MAPS[0], 0.005), (MAPS[0], 0.01), (MAPS[0], 0.05),
        (MAPS[1], 0.005), (MAPS[1], 0.01), (MAPS[1], 0.05)]
    raw = [r["sign_test_p"] for r in rows]
    assert raw[0] == 2 / 2**30 and raw[3] == 2 / 2**10 and raw[4] == 1.0
    assert raw[8] is None and rows[8]["n_pairs"] == 0
    expected = holm([1.0 if p is None else p for p in raw])
    assert [r["holm_p"] for r in rows[:8]] == pytest.approx(expected[:8])
    assert rows[0]["wins"] == 30 and rows[0]["losses"] == 0 and rows[0]["ties"] == 0
    assert rows[3]["wins"] == 0 and rows[3]["losses"] == 10
    assert rows[0]["mean_difference"] == -5.0 and rows[0]["ci_low"] == rows[0]["ci_high"] == -5.0
    outcomes = [r["outcome"] for r in rows]
    # Holm: the unanimous 10-seed cells (p = 2 / 2**10) adjust to 7 x p = 0.0137; the
    # 9-of-10 cell (p = 22 / 2**10 = 0.0215) to 4 x p = 0.0859, above 0.05.
    assert outcomes == ["win", "win", "tie", "loss", "tie", "win", "tie", "win", "incomplete"]
    summary = gate_summary(rows, "es_v2")
    assert (summary["wins"], summary["losses"], summary["ties"], summary["incomplete"]) == (
        4, 1, 3, 1)
    assert summary["family_size"] == 9 and summary["most_cases"] is False
    assert summary["outcome"] == "mixed"
    assert summary["primary_metric"] == "measurement_backlog_area"


def test_e5b_report_tables_on_a_tiny_batch(tmp_path: Path):
    from mapf_warehouse.experiments.m2_e5b import (
        confirmatory_gate,
        decision_rows,
        decision_summary,
        descriptive_statistics,
        diagnostics_summary,
        evaluation_tables,
        failure_table,
    )
    from mapf_warehouse.experiments.storage import run_batch

    seeds = (41010, 41011, 41012)
    configs = [_case(p, seed=s, **extra) for s in seeds
               for p, extra in (("nearest", {}), ("risk_aware", {}), ("busy_robot_wait", {}),
                                ("risk_aware", {"condition": "no_risk"}))]
    output = tmp_path / "e5b"
    run_batch(configs, output, decisions=True, workers=2, budget_seconds=12 * 700)
    tables = evaluation_tables(output, [])
    header = ["metric", "map", "arrival_rate", "policy", "planned_seeds", "n_seeds",
              "training_members_per_seed", "status", "mean", "sd"]
    assert list(tables["summary"][0]) == header
    comparisons = {(r["metric"], r["treatment"], r["reference"]): r
                   for r in tables["comparisons"]}
    assert ("total_reward", "busy_robot_wait", "risk_aware") in comparisons
    assert ("total_reward", "risk_aware@no_risk", "risk_aware") in comparisons
    assert ("total_reward", "risk_aware", "nearest") in comparisons
    row = comparisons[("total_reward", "busy_robot_wait", "risk_aware")]
    assert row["n_pairs"] == 3 and row["status"] == "complete"
    assert list(row)[:9] == ["metric", "map", "arrival_rate", "treatment", "reference",
                             "planned_seeds", "dropped_seeds", "status", "n_pairs"]
    failures, counts = failure_table(output, [])
    assert failures == [] and not counts
    statistics = descriptive_statistics(tables["comparisons"], {"small": (("heavy", 0.25),)},
                                        "busy_robot_wait", counts)
    described = {(r["metric"], r["treatment"], r["reference"]): r for r in statistics}
    assert len(described) == len(statistics) == len(tables["comparisons"])
    busy = described[("total_reward", "busy_robot_wait", "risk_aware")]
    assert busy["load"] == "heavy" and busy["better"] == "higher"
    assert busy["wins"] == row["positive"] and busy["losses"] == row["negative"]
    assert "holm_p" not in busy and busy["confirmatory"] is False
    backlog = described[("measurement_backlog_area", "busy_robot_wait", "risk_aware")]
    assert backlog["better"] == "lower" and backlog["confirmatory"] is True
    reference = comparisons[("measurement_backlog_area", "busy_robot_wait", "risk_aware")]
    assert backlog["wins"] == reference["negative"]
    assert (backlog["ci_low"], backlog["ci_high"]) == tuple(reference["bootstrap_interval"])
    gate = confirmatory_gate(tables["comparisons"], "busy_robot_wait",
                             {"small": (("heavy", 0.25),), MAPS[0]: (), MAPS[1]: ()})
    assert len(gate) == 1 and gate[0]["holm_p"] == gate[0]["sign_test_p"]
    assert gate[0]["outcome"] in ("win", "tie", "loss")
    rows = decision_rows(output, [])
    assert len(rows) == len(configs) and all(r["replay_matches"] for r in rows)
    summary = {(r["policy"], r["arrival_rate"]): r for r in decision_summary(rows)}
    assert list(next(iter(summary.values()))) == [
        "policy", "arrival_rate", "episodes", "complete_episodes",
        "wait_rate_when_assignable", "agreement_with_nearest", "table_coverage"]
    assert summary[("risk_aware", 0.25)]["wait_rate_when_assignable"] == 0.0
    assert summary[("busy_robot_wait", 0.25)]["wait_rate_when_assignable"] > 0.0
    full = diagnostics_summary(rows)
    assert {r["policy"] for r in full} == {"nearest", "risk_aware", "busy_robot_wait",
                                           "risk_aware@no_risk"}
    assert all(r["recorder_matches_episode"] == r["episodes"] == 3 for r in full)


def test_report_keeps_numeric_looking_case_ids_as_text(tmp_path: Path):
    """A 16-hex case id can look like a number; the report must still match it."""
    import csv

    from mapf_warehouse.experiments.m2_e5b import decision_rows, failure_table
    from mapf_warehouse.experiments.storage import run_batch

    configs = [_case(p, seed=CHECK_SEEDS[0]) for p in ("nearest", "risk_aware", "busy_robot_wait")]
    output = tmp_path / "ids"
    manifest = run_batch(configs, output, decisions=True)
    # Leading zero, and two ids that float() reads as inf: before drop-15's fix these became
    # three false failures and one decision row paired with the wrong episode.
    new_ids = dict(zip([c["id"] for c in manifest["cases"]],
                       ["0123456789012345", "1234e56789012345", "98e7654321098765"], strict=True))
    for case in manifest["cases"]:
        case["id"] = new_ids[case["id"]]
    (output / "manifest.json").write_text(json.dumps(manifest))
    for name in ("episodes.csv", "decisions.csv"):
        with (output / name).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["case_id"] = new_ids[row["case_id"]]
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    failures, counts = failure_table(output, [])
    assert failures == [] and not counts
    rows = decision_rows(output, [])
    assert sorted(r["case_id"] for r in rows) == sorted(new_ids.values())
    assert all(r["replay_matches"] for r in rows)


# ---------------------------------------------------------------- learners, workers and guards


@pytest.fixture(scope="module")
def v2_checkpoints(tmp_path_factory) -> dict[str, str]:
    """Tiny trained checkpoints of the four v2 learners (no evaluation seed is simulated)."""
    from mapf_warehouse.experiments.m2_train import run_training

    small_dqn = {"hidden_size": 8, "batch_size": 4, "replay_capacity": 64,
                 "learning_starts": 8, "value_warmup_episodes": 1}
    hyper = {"es_v2": {"population": 2}, "tabular_v2": {}, "dqn_v2": small_dqn,
             "double_dqn_v2": small_dqn}
    config = M2Config(
        training_seeds=(10000,), validation_seeds=(41000,), evaluation_seeds=(41010,),
        loads=(("light", 0.08), ("heavy", 0.22)), warmup_steps=5, measurement_steps=40,
        episodes=2, validation_every=2,
        learners=tuple({"name": name, "algorithm": name, "hyperparameters": h}
                       for name, h in hyper.items()),
        run_timeout_seconds=120, budget_seconds=2000, episode_timeout_seconds=30)
    manifest = run_training(config, tmp_path_factory.mktemp("v2") / "train")
    assert all(run["status"] == "complete" for run in manifest["runs"])
    return {run["algorithm"]: run["selected_checkpoint"] for run in manifest["runs"]}


def _v1_checkpoint(algorithm: str) -> dict:
    manifest = json.loads((ROOT / "results/paper/m2/train-v1/manifest.json").read_text())
    run = next(r for r in manifest["runs"] if r["algorithm"] == algorithm)
    extra = {} if algorithm == "tabular" else {"policy_hidden_size": run["hidden_size"]}
    return {"policy_checkpoint": run["selected_checkpoint"], **extra}


@pytest.mark.parametrize("policy", ["tabular", "dqn", *V2_ALGORITHMS])
def test_recorded_decisions_change_no_learner_episode(policy, v2_checkpoints):
    from mapf_warehouse.experiments.m2_diagnostics import diagnose_case

    extra = ({"policy_checkpoint": v2_checkpoints[policy]} if policy in V2_ALGORITHMS
             else _v1_checkpoint(policy))
    config = _case(policy, seed=CHECK_SEEDS[1], rate=0.22, **extra)
    plain = run_episode(config)
    recorded = run_episode(config, decisions=True)
    assert _same_metrics(plain["metrics"], recorded["metrics"])
    assert [t["unfinished_count"] for t in plain["ticks"]] == \
        [t["unfinished_count"] for t in recorded["ticks"]]
    counts = recorded["decisions"]
    assert counts["total_reward"] == recorded["metrics"]["total_reward"]
    replay = diagnose_case(config)
    for key, value in counts.items():
        assert replay[key] == value, key


class _DyingPool:
    """Stands in for ProcessPoolExecutor: the first worker dies and breaks the pool."""

    def __init__(self, max_workers):
        self.broken = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool

        if self.broken:
            raise BrokenProcessPool("A process in the process pool was terminated abruptly")
        self.broken = True
        future = Future()
        future.set_exception(BrokenProcessPool("A child process terminated abruptly"))
        return future


def test_a_dead_batch_worker_leaves_resumable_cases(tmp_path: Path, monkeypatch):
    from mapf_warehouse.experiments import storage

    configs = [_case("risk_aware", seed=s) for s in (*CHECK_SEEDS, 41012)]
    output = tmp_path / "batch"
    with monkeypatch.context() as patch:
        patch.setattr(storage, "ProcessPoolExecutor", _DyingPool)
        with pytest.raises(RuntimeError, match="resume the batch"):
            storage.run_batch(configs, output, workers=2, budget_seconds=3 * 700)
    manifest = json.loads((output / "manifest.json").read_text())
    # The dead worker's case and the one refused by the broken pool are interrupted, not
    # terminal errors; the third case never started.
    assert [c["status"] for c in manifest["cases"]] == ["interrupted", "interrupted", "pending"]
    assert all("BrokenProcessPool" in c["attempts"][0]["error"] for c in manifest["cases"][:2])
    resumed = storage.run_batch(configs, output, workers=2, budget_seconds=3 * 700, resume=True)
    assert [c["status"] for c in resumed["cases"]] == ["horizon_reached"] * 3
    assert [len(c["attempts"]) for c in resumed["cases"]] == [2, 2, 1]


def test_a_dead_training_worker_leaves_resumable_runs(tmp_path: Path, monkeypatch):
    from mapf_warehouse.experiments import m2_train

    config = M2Config(
        training_seeds=(10000, 10001), validation_seeds=(41000,), evaluation_seeds=(41010,),
        loads=(("light", 0.08), ("heavy", 0.22)), warmup_steps=5, measurement_steps=40,
        episodes=2, validation_every=2,
        learners=({"name": "es_v2", "algorithm": "es_v2", "hyperparameters": {"population": 2}},),
        run_timeout_seconds=120, budget_seconds=2000, episode_timeout_seconds=30)
    output = tmp_path / "train"
    with monkeypatch.context() as patch:
        patch.setattr(m2_train, "ProcessPoolExecutor", _DyingPool)
        with pytest.raises(RuntimeError, match="resume to retry"):
            m2_train.run_training(config, output, workers=2)
    manifest = json.loads((output / "manifest.json").read_text())
    assert [r["status"] for r in manifest["runs"]] == ["interrupted", "interrupted"]
    assert all(r["attempts"][-1]["status"] == "interrupted" for r in manifest["runs"])
    resumed = m2_train.run_training(config, output, workers=2, resume=True)
    assert [r["status"] for r in resumed["runs"]] == ["complete", "complete"]
    assert [len(r["attempts"]) for r in resumed["runs"]] == [2, 2]


def test_final_e5b_refuses_seeds_outside_the_post_hoc_evaluation_split(tmp_path: Path):
    from mapf_warehouse.experiments.m2_e5b import run_e5b

    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([_case("risk_aware", seed=20000).to_dict()]))
    with pytest.raises(ValueError, match="post-hoc evaluation seeds"):
        run_e5b(cases, tmp_path / "out", purpose="final")
    assert not (tmp_path / "out").exists()


def test_report_inputs_must_match_the_evaluated_case_list():
    from mapf_warehouse.experiments.m2_e5b import check_report_inputs

    loads = {"small": (("heavy", 0.25),), MAPS[0]: (("light", 0.005),)}
    cases = [{"config": {"map_name": "small", "arrival_rate": 0.25, "policy": "es_v2",
                         "policy_checkpoint": "a.npz"}},
             {"config": {"map_name": MAPS[0], "arrival_rate": 0.005, "policy": "es_v2",
                         "policy_checkpoint": "a.npz"}},
             {"config": {"map_name": MAPS[0], "arrival_rate": 0.005, "policy": "risk_aware",
                         "policy_checkpoint": None}}]
    check_report_inputs({"cases": cases}, "es_v2", loads)
    with pytest.raises(ValueError, match="names dqn_v2"):
        check_report_inputs({"cases": cases}, "dqn_v2", loads)
    with pytest.raises(ValueError, match="load selection"):
        check_report_inputs({"cases": cases}, "es_v2", {**loads, "small": (("heavy", 0.2),)})
