"""Drop-14 M2 revision: greedy prior, semi-MDP learning, dueling scorer, features, tabular
repair, evolution-strategies policy search."""

import json
import random
from dataclasses import dataclass, fields
from inspect import signature
from pathlib import Path

import numpy as np
import pytest

from mapf_warehouse.assignment import (
    AssignAction,
    PriorOnlyPolicy,
    ResidualDQNAgent,
    ResidualEvolutionStrategy,
    ResidualTabularQ,
    RiskAwareGreedy,
    WaitAction,
)
from mapf_warehouse.assignment.dqn_v2 import DuelingScorer
from mapf_warehouse.assignment.es_v2 import PARAMETER_NAMES
from mapf_warehouse.assignment.features import (
    ACTION_FEATURES,
    STATE_FEATURES,
    encode_decision,
)
from mapf_warehouse.assignment.prior import prior_scores, select_by_preference
from mapf_warehouse.assignment.semi_mdp import (
    SemiMDPTransition,
    monte_carlo_returns,
    run_semi_mdp_episode,
)
from mapf_warehouse.assignment.state import (
    AssignmentDecisionContext,
    AssignmentObservation,
    BusyRobotFeatures,
    CandidateFeatures,
    DecisionExtras,
    RobotSnapshot,
)
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import (
    build_environment,
    build_policy,
    run_episode,
)
from mapf_warehouse.simulation.task_generator import PickupDeliveryTask

RISK_MODEL = "results/hmm_segment_learning_m1_c3/learned_model.json"
# Fresh validation-check seeds (protocol post_hoc_seed_splits); never evaluation seeds.
CHECK_SEEDS = (41010, 41011)


def _context(rows, *, robots=None, queue=1, busy=()):
    """Hand-built rich context; ``rows`` are (robot_id, distance, risk_sum)."""
    candidates = tuple(CandidateFeatures(rid, float(d), float(r), 3.0, min(1.0, float(r)))
                       for rid, d, r in rows)
    names = robots or [rid for rid, _, _ in rows]
    snapshots = tuple(RobotSnapshot(rid, (0, i), rid in {c.robot_id for c in candidates},
                                    0, None) for i, rid in enumerate(names))
    idle = sum(s.idle for s in snapshots)
    tasks = tuple(PickupDeliveryTask(f"t{i}", (1, 1), (2, 2), 0) for i in range(queue))
    observation = AssignmentObservation(
        tick=5, arrival_horizon=50, pending_tasks=tasks, robots=snapshots,
        global_features=(5.0, 50.0, float(queue), float(queue + len(busy)), float(idle),
                         float(len(snapshots) - idle), 2.0, 0.1))
    actions = tuple(AssignAction(c.robot_id) for c in candidates) + (WaitAction(),)
    extras = DecisionExtras(10.0, 2.0, 4.0, tuple(BusyRobotFeatures(*b) for b in busy))
    return AssignmentDecisionContext(observation, candidates, actions, extras)


# ---------------------------------------------------------------- prior-only control


@pytest.mark.parametrize("rows, expected", [
    # Exact cost tie (3 + 5*0.2 == 2 + 5*0.4 == 4.0): the shorter pickup path wins.
    ([("robot-1", 3, 0.2), ("robot-2", 2, 0.4)], "robot-2"),
    # Exact tie on cost and distance: lower robot ID in string order ("robot-10" < "robot-2").
    ([("robot-2", 4, 0.5), ("robot-10", 4, 0.5)], "robot-10"),
    # A farther, safer robot beats a near, risky one.
    ([("robot-0", 1, 2.0), ("robot-3", 5, 0.0)], "robot-3"),
    # A single candidate is assigned; Wait never wins against the best assignment.
    ([("robot-1", 9, 3.0)], "robot-1"),
])
def test_prior_only_control_matches_risk_aware_greedy_on_ties(rows, expected):
    context = _context(rows)
    greedy = RiskAwareGreedy(5.0).select_action(context)
    assert greedy == AssignAction(expected)
    assert PriorOnlyPolicy(5.0).select_action(context) == greedy
    # Untrained v2 learners are the control: their residual starts at exactly zero.
    assert ResidualDQNAgent(seed=0).select_action(context) == greedy
    assert ResidualTabularQ(seed=0).select_action(context) == greedy
    assert ResidualEvolutionStrategy(seed=0).select_action(context) == greedy


def test_prior_only_control_matches_greedy_on_random_tied_contexts():
    rng = random.Random(7)
    learners = (PriorOnlyPolicy(5.0), ResidualDQNAgent(seed=1), ResidualTabularQ(seed=1),
                ResidualEvolutionStrategy(seed=1))
    for _ in range(2_000):
        count = rng.randint(1, 3)
        # Coarse values make exact ties on cost and distance frequent.
        rows = [(f"robot-{rng.randint(0, 12)}", rng.randint(0, 6), rng.choice((0.0, 0.2, 0.4, 0.6)))
                for _ in range(count)]
        if len({rid for rid, _, _ in rows}) != len(rows):
            continue
        rows.sort(key=lambda row: (row[1], row[0]))
        context = _context(rows)
        greedy = RiskAwareGreedy(5.0).select_action(context)
        assert all(policy.select_action(context) == greedy for policy in learners)


def test_prior_scores_rank_greedy_first_and_wait_strictly_below():
    context = _context([("robot-1", 3, 0.25), ("robot-2", 2, 0.5), ("robot-3", 6, 0.0)])
    scores = prior_scores(context, risk_weight=5.0, wait_margin=1.0)
    assert scores["assign:robot-1"] == 0.0  # 3 + 1.25 = 4.25 is the minimum cost
    assert scores["assign:robot-2"] == pytest.approx(-0.25)
    assert scores["assign:robot-3"] == pytest.approx(-1.75)
    assert scores["wait"] == -1.0
    only_wait = _context([], robots=["robot-1"], queue=1)
    assert prior_scores(only_wait) == {"wait": 0.0}
    assert select_by_preference(only_wait, {"wait": 0.0}) == WaitAction()


def _episode_actions(policy, environment, seed):
    environment.reset(seed=seed)
    actions, total = [], 0.0
    for _ in range(environment.arrival_horizon):
        context = environment.decision_context()
        action = policy.select_action(context)
        actions.append(action)
        transition = environment.step(action)
        total += transition.reward
        if transition.done:
            break
    return actions, total


@pytest.mark.parametrize("rate", [0.08, 0.22])
def test_prior_only_control_replays_risk_aware_greedy_episodes(rate):
    config = EpisodeConfig(map_name="small", seed=CHECK_SEEDS[0], arrival_rate=rate,
                           warmup_steps=20, measurement_steps=180, max_steps=200,
                           risk_model_path=RISK_MODEL)
    environment, _, _ = build_environment(config)
    environment.rich_context = True
    for seed in CHECK_SEEDS:
        reference = _episode_actions(RiskAwareGreedy(5.0), environment, seed)
        for policy in (PriorOnlyPolicy(5.0), ResidualDQNAgent(seed=2), ResidualTabularQ(seed=2),
                       ResidualEvolutionStrategy(seed=2)):
            assert _episode_actions(policy, environment, seed) == reference


def test_prior_only_policy_runs_through_the_episode_runner():
    common = {"map_name": "small", "seed": CHECK_SEEDS[1], "arrival_rate": 0.2, "warmup_steps": 10,
                  "measurement_steps": 90, "max_steps": 100, "risk_model_path": RISK_MODEL}
    greedy = run_episode(EpisodeConfig(policy="risk_aware", **common))["metrics"]
    control = run_episode(EpisodeConfig(policy="prior_only", **common))["metrics"]
    for key in ("total_reward", "tasks_completed", "measurement_backlog_area",
                "arrival_trace_sha256", "hidden_trace_sha256"):
        assert control[key] == greedy[key]


# ---------------------------------------------------------------- semi-MDP transitions


@dataclass
class _Step:
    reward: float
    done: bool
    info: dict
    observation: object = None


class _ScriptedEnvironment:
    """Minimal environment: per tick, the number of candidates and the reward."""

    def __init__(self, script, *, terminal_at=None):
        self.script, self.terminal_at = script, terminal_at
        self.done, self.tick = False, 0

    def reset(self, seed=None):
        self.done, self.tick = False, 0

    def decision_context(self):
        count = self.script[self.tick][0] if self.tick < len(self.script) else 0
        rows = [(f"robot-{i}", i + 1, 0.0) for i in range(count)]
        context = _context(rows, robots=["robot-0", "robot-1"])
        return context if count else AssignmentDecisionContext(
            context.observation, (), (WaitAction(),), context.extras)

    def step(self, action):
        reward = self.script[self.tick][1]
        self.tick += 1
        self.done = self.terminal_at is not None and self.tick >= self.terminal_at
        return _Step(reward, self.done, {})


def test_semi_mdp_folds_forced_waits_into_discounted_decision_transitions():
    # Ticks: decision, forced, forced, decision, forced (then terminal).
    script = [(2, -1.0), (0, -2.0), (0, -3.0), (1, -4.0), (0, -5.0)]
    stored, chosen = [], []

    def choose(context):
        chosen.append(context.observation.tick)
        return context.valid_actions[0], len(chosen)

    environment = _ScriptedEnvironment(script, terminal_at=5)
    total, truncated = run_semi_mdp_episode(environment, choose=choose, store=stored.append,
                                            discount=0.9, reward_scale=0.5, max_steps=50)
    assert total == -15.0 and not truncated
    assert len(chosen) == 2 and [t.payload for t in stored] == [1, 2]
    first, last = stored
    assert first.ticks == 3 and not first.terminal and first.next_context is not None
    assert first.reward == pytest.approx(0.5 * (-1.0 - 0.9 * 2.0 - 0.81 * 3.0))
    assert first.discount == pytest.approx(0.9**3)
    # The episode ended: no successor, no bootstrap.
    assert last.terminal and not last.truncated and last.next_context is None
    assert last.reward == pytest.approx(0.5 * (-4.0 - 0.9 * 5.0)) and last.ticks == 2


def test_semi_mdp_bootstraps_a_truncated_final_transition():
    script = [(2, -1.0), (0, -1.0), (0, -1.0), (0, -1.0)]
    stored = []
    environment = _ScriptedEnvironment(script)
    _, truncated = run_semi_mdp_episode(
        environment, choose=lambda c: (c.valid_actions[0], None), store=stored.append,
        discount=0.5, max_steps=3)
    assert truncated and len(stored) == 1
    (last,) = stored
    assert last.truncated and not last.terminal and last.ticks == 3
    # The cut state (a forced-wait state here) is kept so the learner can bootstrap from it.
    assert last.next_context is not None and last.next_context.valid_actions == (WaitAction(),)
    assert last.discount == pytest.approx(0.125)


def test_dqn_v2_targets_bootstrap_except_at_terminal_ends():
    agent = ResidualDQNAgent(seed=3, batch_size=2, replay_capacity=8, learning_starts=100,
                             reward_scale=1.0)
    context = _context([("robot-1", 2, 0.0), ("robot-2", 5, 0.0)])
    following = _context([("robot-1", 1, 0.0), ("robot-2", 4, 0.0)])
    (current, _), _tokens = agent._encode(context), None
    encoded_next, _ = agent._encode(following)
    agent.replay.add(current, 0, -3.0, 0.81, False, encoded_next)
    agent.replay.add(current, 1, -2.0, 0.9, True, encoded_next)
    targets = agent.bootstrap_targets(np.asarray([0, 1]))
    # Untrained scorer: V = A = 0, so Q(s', a') is the prior (best assignment scores 0).
    assert targets[0] == pytest.approx(-3.0 + 0.81 * 0.0)
    assert targets[1] == pytest.approx(-2.0)


# ---------------------------------------------------------------- dueling scorer


def _scorer_batch(seed=0):
    rng = np.random.default_rng(seed)
    scorer = DuelingScorer(3, 2, 5, rng)
    for name in ("w_v2", "b_v2", "w_a2", "b_a2"):
        scorer.params[name][...] = rng.normal(0.0, 0.5, scorer.params[name].shape)
    xs = rng.normal(size=(4, 3))
    xa = rng.normal(size=(4, 3, 2))
    mask = np.asarray([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=float)
    taken = np.asarray([2, 1, 0, 0])
    prior = rng.normal(size=4)
    targets = rng.normal(size=4)
    return scorer, (xs, xa, mask, taken, prior, targets)


def test_dueling_advantages_are_centred_over_valid_actions_only():
    scorer, (xs, xa, mask, *_rest) = _scorer_batch()
    _, centred = scorer.evaluate(xs, xa, mask)
    assert np.allclose((centred * mask).sum(axis=1), 0.0)
    assert np.all(centred[mask == 0] == 0.0)


def test_untrained_dueling_advantages_are_exactly_zero():
    scorer = DuelingScorer(3, 2, 5, np.random.default_rng(1))
    _, centred = scorer.evaluate(np.ones((2, 3)), np.ones((2, 4, 2)), np.ones((2, 4)))
    assert np.all(centred == 0.0)


def test_dueling_gradients_match_finite_differences():
    scorer, batch = _scorer_batch(4)
    grads, _ = scorer.gradients(*batch, huber_delta=None)
    xs, xa, mask, taken, prior, targets = batch

    def loss():
        value, centred = scorer.evaluate(xs, xa, mask)
        q = prior + value + centred[np.arange(len(xs)), taken]
        return float(np.mean((q - targets) ** 2))

    for name, gradient in grads.items():
        parameter = scorer.params[name]
        for index in list(np.ndindex(parameter.shape))[:6]:
            original = parameter[index]
            parameter[index] = original + 1e-6
            upper = loss()
            parameter[index] = original - 1e-6
            lower = loss()
            parameter[index] = original
            assert gradient[index] == pytest.approx((upper - lower) / 2e-6, rel=1e-4, abs=1e-7)


# ---------------------------------------------------------------- features and leaks


def test_v2_features_never_read_hidden_congestion():
    config = EpisodeConfig(map_name="small", seed=CHECK_SEEDS[0], arrival_rate=0.25,
                           warmup_steps=0, measurement_steps=60, max_steps=60,
                           risk_model_path=RISK_MODEL)
    environment, simulation, _ = build_environment(config)
    environment.rich_context = True
    policy = RiskAwareGreedy(5.0)
    checked = 0
    for _ in range(60):
        before = environment.decision_context()
        if before.candidates and before.extras.busy_robots:
            states = simulation.congestion_generator._states
            saved = dict(states)
            for key in states:  # Rewrite every hidden state without new sensing.
                states[key] = (states[key] + 1) % 3
            after = environment.decision_context()
            states.update(saved)
            assert after == before
            state_a, rows_a, _ = encode_decision(before)
            state_b, rows_b, _ = encode_decision(after)
            assert np.array_equal(state_a, state_b) and np.array_equal(rows_a, rows_b)
            checked += 1
        environment.step(policy.select_action(before))
    assert checked >= 5
    # Feature code receives the policy context only, never the environment or simulator.
    assert list(signature(encode_decision).parameters) == [
        "context", "risk_weight", "candidate_count"]
    for record in (AssignmentObservation, RobotSnapshot, CandidateFeatures,
                   BusyRobotFeatures, DecisionExtras, AssignmentDecisionContext):
        names = {f.name for f in fields(record)}
        assert not any(word in name for name in names for word in ("hidden", "true", "oracle"))


def test_v2_feature_vectors_have_documented_sizes_and_map_relative_ranges():
    context = _context([("robot-1", 2, 0.4), ("robot-2", 8, 0.0)],
                       robots=["robot-1", "robot-2", "robot-3"], queue=2,
                       busy=[("robot-3", 1.0, 1.0)])
    state, rows, tokens = encode_decision(context)
    assert state.shape == (len(STATE_FEATURES),)
    assert rows.shape == (3, len(ACTION_FEATURES))
    assert tokens == ("assign:robot-1", "assign:robot-2", "wait")
    assert np.all(np.isfinite(state)) and np.all(np.isfinite(rows))
    assert rows[2, 0] == 1.0 and rows[0, 0] == 0.0 and rows[1, 1] == 0.5
    # The busy robot reaches the pickup in 2 ticks: not sooner than robot-1 (2), sooner than robot-2 (8).
    assert state[STATE_FEATURES.index("busy_sooner_fraction")] == pytest.approx(0.0)
    assert rows[1, ACTION_FEATURES.index("busy_eta_vs_d")] < 0.0
    with pytest.raises(ValueError, match="rich_context"):
        encode_decision(AssignmentDecisionContext(context.observation, context.candidates,
                                                  context.valid_actions, None))


# ---------------------------------------------------------------- tabular repair


def test_tabular_v2_keys_drop_robot_ids_and_unseen_entries_follow_the_prior():
    agent = ResidualTabularQ(seed=5, reward_scale=1.0)
    first = _context([("robot-7", 2, 0.0), ("robot-9", 4, 0.0)])
    renamed = _context([("robot-1", 2, 0.0), ("robot-3", 4, 0.0)])
    keys = [agent.action_key(first, a) for a in first.valid_actions]
    assert keys == [agent.action_key(renamed, a) for a in renamed.valid_actions]
    assert not any("robot" in str(part) for key in keys for part in key)
    # Learn only the greedy entry: its residual moves; untried actions keep the prior's order.
    state = agent.state_key(first)
    for _ in range(20):
        agent.update(SemiMDPTransition((state, keys[0], 0.0), -10.0, 0.5, 2, None, True, False))
    values = agent.q_values(first)
    baseline = agent.state_values[state]
    assert values["assign:robot-9"] == pytest.approx(-2.0 + baseline)
    assert values["wait"] == pytest.approx(-1.0 + baseline)
    assert agent.select_action(first) == RiskAwareGreedy(5.0).select_action(first)
    assert agent.coverage(first) == {"any": True, "full": False}


def test_tabular_v2_full_coverage_needs_min_visits_for_every_valid_action():
    agent = ResidualTabularQ(seed=6, min_visits=2)
    context = _context([("robot-1", 2, 0.0)])
    state = agent.state_key(context)
    for action in context.valid_actions:
        key = agent.action_key(context, action)
        for _ in range(2):
            agent.update(SemiMDPTransition((state, key, 0.0), -1.0, 0.9, 1, None, True, False))
    assert agent.coverage(context) == {"any": True, "full": True}


# ---------------------------------------------------------------- training and checkpoints


def _small_environment(seed=CHECK_SEEDS[0], rate=0.2):
    config = EpisodeConfig(map_name="small", seed=seed, arrival_rate=rate, warmup_steps=0,
                           measurement_steps=40, max_steps=40, risk_model_path=RISK_MODEL)
    environment, _, _ = build_environment(config)
    environment.rich_context = True
    return environment


def test_v2_learners_train_and_restore_through_the_harness(tmp_path: Path):
    environment = _small_environment()
    dqn = ResidualDQNAgent(seed=8, batch_size=8, learning_starts=8, replay_capacity=64,
                           hidden_size=8, value_warmup_episodes=1, value_warmup_steps=20)
    tabular = ResidualTabularQ(seed=8, value_warmup_episodes=1)
    for episode in range(3):
        assert np.isfinite(dqn.train_episode(environment, seed=100 + episode, max_steps=40))
        assert np.isfinite(tabular.train_episode(environment, seed=100 + episode, max_steps=40))
    assert dqn.updates > 0 and tabular.steps > 0 and dqn.episodes_trained == 3
    dqn.save(tmp_path / "dqn.npz")
    (tmp_path / "tab.json").write_text(json.dumps(tabular.checkpoint_payload()))
    context = environment.decision_context()
    common = {"map_name": "small", "seed": CHECK_SEEDS[0], "risk_model_path": RISK_MODEL}
    restored_dqn = build_policy(EpisodeConfig(policy="dqn_v2",
                                              policy_checkpoint=str(tmp_path / "dqn.npz"),
                                              **common), ROOT)
    restored_tab = build_policy(EpisodeConfig(policy="tabular_v2",
                                              policy_checkpoint=str(tmp_path / "tab.json"),
                                              **common), ROOT)
    assert restored_dqn.preferences(context) == dqn.preferences(context)
    assert restored_tab.q_values(context) == tabular.q_values(context)
    with pytest.raises(ValueError, match="variant"):
        build_policy(EpisodeConfig(policy="double_dqn_v2",
                                   policy_checkpoint=str(tmp_path / "dqn.npz"), **common), ROOT)


def test_value_warm_start_only_collects_then_fits_v_to_monte_carlo_returns():
    environment = _small_environment(rate=0.3)
    agent = ResidualDQNAgent(seed=9, batch_size=8, learning_starts=8, replay_capacity=256,
                             hidden_size=8, value_warmup_episodes=2, value_warmup_steps=300,
                             learning_rate=5e-3, reward_scale=0.1, discount=0.9)
    agent.train_episode(environment, seed=200, max_steps=40)
    assert agent.updates == 0 and len(agent.replay) > 0
    assert np.all(agent.online.params["w_a2"] == 0.0)  # advantages untouched in warm-up
    before = agent.online.state()
    agent.train_episode(environment, seed=201, max_steps=40)
    assert agent.updates == 0
    assert not np.array_equal(before["b_v2"], agent.online.params["b_v2"])
    assert np.all(agent.online.params["w_a2"] == 0.0)
    # The fitted value is negative (task backlog costs) and the target network matches.
    context = environment.decision_context()
    (state, xa, mask, _), _ = agent._encode(context)
    value, _ = agent.online.evaluate(state[None], xa[None], mask[None])
    assert value[0] < 0.0
    assert all(np.array_equal(agent.target.params[k], agent.online.params[k])
               for k in agent.online.params)
    agent.train_episode(environment, seed=202, max_steps=40)
    assert agent.updates > 0


def test_monte_carlo_returns_skip_the_unobserved_tail_of_truncated_episodes():
    episode = [SemiMDPTransition(i, -1.0, 0.5, 10, None, False, i == 2) for i in range(3)]
    # gamma = 0.5: cutoff 3 / (1 - 0.5) = 6 ticks; all three decisions are 10+ ticks from the cut.
    returns = monte_carlo_returns(episode, 0.5)
    assert [payload.payload for payload, _ in returns] == [0, 1, 2]
    assert returns[0][1] == pytest.approx(-1.0 + 0.5 * (-1.0 + 0.5 * -1.0))
    near_cut = [SemiMDPTransition(0, -1.0, 0.9, 5, None, False, True)]
    assert monte_carlo_returns(near_cut, 0.9) == []  # 5 ticks < 3 / 0.1 = 30


def test_undiscounted_warm_start_uses_only_terminal_episode_returns():
    truncated = [SemiMDPTransition(0, -5.0, 1.0, 100, None, False, True)]
    assert monte_carlo_returns(truncated, 1.0) == []
    terminal = [SemiMDPTransition(0, -5.0, 1.0, 100, None, True, False)]
    assert monte_carlo_returns(terminal, 1.0) == [(terminal[0], -5.0)]


def test_v2_evaluation_environment_gets_rich_context():
    config = EpisodeConfig(map_name="small", policy="prior_only", seed=CHECK_SEEDS[0],
                           risk_model_path=RISK_MODEL)
    environment, _, _ = build_environment(config)
    assert environment.decision_context().extras is None
    environment, _, _ = build_environment(EpisodeConfig(
        map_name="small", policy="dqn_v2", policy_checkpoint="unused.npz", seed=CHECK_SEEDS[0],
        risk_model_path=RISK_MODEL))
    assert environment.decision_context().extras is not None


# ---------------------------------------------------------------- mid-episode states


def _mid_episode(rate=0.3, seed=300, ticks=12):
    environment = _small_environment(rate=rate)
    environment.reset(seed=seed)
    greedy = RiskAwareGreedy(5.0)
    for _ in range(ticks):
        environment.step(greedy.select_action(environment.decision_context()))
    # Stop at the next real decision (two or more valid actions).
    while len(environment.decision_context().valid_actions) < 2:
        environment.step(greedy.select_action(environment.decision_context()))
    return environment


# ---------------------------------------------------------------- evolution strategies


def test_es_utilities_keep_the_sign_and_rank_the_size():
    utilities = ResidualEvolutionStrategy.utilities(np.asarray([5.0, -100.0, 0.0, 2.0, -2.0]))
    assert utilities.tolist() == pytest.approx([0.8, -1.0, 0.0, 0.5, -0.5])


def test_es_features_extend_the_action_row_with_wait_times_state():
    from mapf_warehouse.assignment.es_v2 import PARAMETER_NAMES

    context = _context([("robot-1", 3, 0.25), ("robot-2", 2, 0.5)], busy=(("robot-3", 2.0, 1.0),),
                       robots=["robot-1", "robot-2", "robot-3"])
    agent = ResidualEvolutionStrategy(seed=0)
    phi, tokens = agent.raw_features(context)
    state, rows, _ = encode_decision(context)
    assert phi.shape == (3, len(PARAMETER_NAMES)) == (3, len(ACTION_FEATURES) + len(STATE_FEATURES))
    assert tokens[-1] == "wait"
    assert np.array_equal(phi[:, :len(ACTION_FEATURES)], rows)
    assert np.array_equal(phi[-1, len(ACTION_FEATURES):], state)
    assert np.all(phi[:-1, len(ACTION_FEATURES):] == 0.0)
    # Standardised features: the Wait flag stays 0/1; every other feature is 0 on the
    # rows where it does not apply.
    from mapf_warehouse.assignment.es_v2 import (
        FEATURE_MEANS,
        FEATURE_SCALES,
        WAIT_FEATURES,
    )

    z, _ = agent.features(context)
    assert np.array_equal(z[:, 0], phi[:, 0])
    assert np.all(z[:-1, WAIT_FEATURES] == 0.0)
    robot = ~WAIT_FEATURES
    robot[0] = False
    assert np.all(z[-1, robot] == 0.0)
    assert np.allclose(z[0, robot], (phi[0, robot] - FEATURE_MEANS[robot]) / FEATURE_SCALES[robot])
    # A large Wait bias overrides the prior's Wait margin.
    agent.theta[ACTION_FEATURES.index("is_wait")] = 50.0
    assert agent.select_action(context) == WaitAction()


def test_es_pairs_share_a_scenario_and_update_once_per_population(tmp_path: Path):
    environment = _small_environment(rate=0.3)
    agent = ResidualEvolutionStrategy(seed=6, population=2, sigma=2.0, learning_rate=0.5)
    control, _ = agent.episode_return(environment, np.zeros_like(agent.theta), seed=600,
                                      max_steps=40)
    _, greedy_total = _episode_actions(RiskAwareGreedy(5.0), environment, 600)
    assert control == greedy_total
    agent.train_episode(environment, seed=601, max_steps=40)
    assert agent.generations == 0 and not agent.theta.any()
    agent.train_episode(environment, seed=602, max_steps=40)
    assert agent.generations == 1 and agent.episodes_trained == 2
    # The default search moves only Wait weights: robot choice stays greedy's.
    from mapf_warehouse.assignment.es_v2 import ASSIGNMENT_PARAMETERS, PARAMETER_NAMES

    assignment = [PARAMETER_NAMES.index(name) for name in ASSIGNMENT_PARAMETERS]
    assert agent.theta.any() and not agent.theta[assignment].any()
    agent.save(tmp_path / "es.npz")
    restored = build_policy(EpisodeConfig(policy="es_v2", map_name="small",
                                          policy_checkpoint=str(tmp_path / "es.npz"),
                                          seed=CHECK_SEEDS[0], risk_model_path=RISK_MODEL), ROOT)
    assert np.array_equal(restored.theta, agent.theta)
    context = _mid_episode().decision_context()
    assert restored.preferences(context) == agent.preferences(context)


def test_es_v2_is_a_configurable_m2_learner():
    from mapf_warehouse.experiments.m2_config import M2Config
    from mapf_warehouse.experiments.m2_train import make_learner

    spec = {"name": "es_v2", "algorithm": "es_v2",
            "hyperparameters": {"sigma": 0.5, "population": 4}}
    config = M2Config(learners=(spec,), episodes=10, validation_every=5)
    learner = make_learner(config.learners[0], 1, config)
    assert isinstance(learner, ResidualEvolutionStrategy)
    assert learner.sigma == 0.5 and learner.population == 4 and learner.epsilon == 0.0
    with pytest.raises(ValueError, match="unknown"):
        M2Config(learners=({**spec, "hyperparameters": {"epsilon_start": 0.1}},))


# ---------------------------------------------------------------- headroom and pilot reports


def test_busy_robot_rule_waits_only_for_a_sooner_busy_robot():
    from mapf_warehouse.experiments.m2_headroom import BusyRobotWaitRule

    rows, robots = [("robot-1", 6, 0.0), ("robot-2", 8, 0.0)], ["robot-1", "robot-2", "robot-3"]
    sooner = _context(rows, robots=robots, busy=(("robot-3", 2.0, 1.0),))  # ETA 3 < 6
    later = _context(rows, robots=robots, busy=(("robot-3", 5.0, 4.0),))  # ETA 9 > 6
    assert BusyRobotWaitRule().select_action(sooner) == WaitAction()
    assert BusyRobotWaitRule().select_action(later) == AssignAction("robot-1")
    assert BusyRobotWaitRule().select_action(_context(rows)) == AssignAction("robot-1")


def test_target_noise_rollouts_reuse_a_future_and_leave_the_simulator_unchanged():
    from mapf_warehouse.experiments.m2_headroom import rollout_return

    environment = _mid_episode()
    context = environment.decision_context()
    greedy = RiskAwareGreedy(5.0).select_action(context)
    args = {"horizon": 20, "discount": 0.99}
    first = rollout_return(environment, greedy, future=11, **args)
    assert rollout_return(environment, greedy, future=11, **args) == first
    assert environment.decision_context() == context


def test_headroom_and_pilot_summaries_pair_each_policy_with_greedy_on_the_same_seed(
        tmp_path: Path):
    from mapf_warehouse.experiments.m2_headroom import summarize
    from mapf_warehouse.experiments.m2_pilot import summarize_pilot
    from mapf_warehouse.experiments.storage import write_csv

    rows = [{"policy": p, "arrival_rate": 0.2, "seed": s, "total_reward": r,
             "tasks_completed": 1, "assignable": 10, "waits_when_assignable": w,
             "final_backlog": 0}
            for p, s, r, w in [("risk_aware_5", 1, -100.0, 0), ("risk_aware_5", 2, -50.0, 0),
                               ("busy_robot_wait", 1, -90.0, 4),
                               ("busy_robot_wait", 2, -50.0, 2)]]
    busy = {row["policy"]: row for row in summarize(rows)}["busy_robot_wait"]
    assert busy["mean_difference"] == 5.0 and busy["wait_rate_when_assignable"] == 0.3
    assert (busy["wins"], busy["ties"], busy["losses"]) == (1, 1, 0)

    checkpoint = "results/x/train-es_v2/runs/es_v2-10000/attempt-001/best-ep00350.npz"
    write_csv(tmp_path / "episodes.csv", [
        {"status": "horizon_reached", "arrival_rate": 0.2, "seed": s, "policy": p,
         "policy_checkpoint": c, "total_reward": r}
        for p, c, s, r in [("risk_aware", "", 1, -100.0), ("risk_aware", "", 2, -50.0),
                           ("prior_only", "", 1, -100.0), ("prior_only", "", 2, -50.0),
                           ("es_v2", checkpoint, 1, -80.0), ("es_v2", checkpoint, 2, -60.0)]])
    summary = {row["policy"]: row for row in summarize_pilot(tmp_path)}
    assert summary["prior_only"]["mean_difference"] == 0.0 and summary["prior_only"]["ties"] == 2
    learned = summary["es_v2[es_v2-10000]"]
    assert learned["mean_difference"] == 5.0 and (learned["wins"], learned["losses"]) == (1, 1)
    assert learned["ci95_low"] <= 5.0 <= learned["ci95_high"]
    assert (tmp_path / "pilot_summary.csv").exists()


# ---------------------------------------------------------------- seeds


def test_post_hoc_seed_splits_are_fresh_and_disjoint():
    protocol = json.loads((ROOT / "configs/experiments/protocol.json").read_text())
    used = {3, 5, 6200, 6201, 7300, 7301, 19000, *range(9000, 9005), *range(10000, 10003),
            *range(20000, 20010), *range(31000, 31005)}
    used |= {seed for split in protocol["seed_splits"].values() for seed in split}
    splits = protocol["post_hoc_seed_splits"]
    flat = [seed for split in splits.values() for seed in split]
    assert len(flat) == len(set(flat))
    assert not set(flat) & used
    assert len(splits["evaluation"]) == 30 and len(splits["validation_check"]) == 10


# ---------------------------------------------------------------- capacity pilot and diagnostics


def test_capacity_rule_picks_the_largest_rate_below_85_percent_of_saturation():
    from mapf_warehouse.experiments.m2_capacity import select_near_capacity

    summary = [{"map_name": "m", "policy": "risk_aware", "arrival_rate": rate,
                "mean_throughput_per_tick": served}
               for rate, served in ((0.10, 0.10), (0.15, 0.149), (0.20, 0.19), (0.25, 0.21),
                                    (0.30, 0.205))]
    summary.append({"map_name": "m", "policy": "nearest", "arrival_rate": 0.30,
                    "mean_throughput_per_tick": 0.5})  # other policies never decide
    choice = select_near_capacity(summary)["m"]
    assert choice["saturation_throughput_per_tick"] == 0.21
    assert choice["near_capacity_arrival_rate"] == 0.15  # 0.20 > 0.85 * 0.21 = 0.1785
    assert choice["offered_utilisation"] == pytest.approx(0.15 / 0.21)


def test_capacity_cases_use_fresh_seeds_and_e5_simulator_settings():
    from mapf_warehouse.experiments.m2_capacity import capacity_cases, capacity_seeds

    seeds = capacity_seeds()
    cases = capacity_cases(seeds, grids={"small": (0.2,)})
    assert {c.seed for c in cases} == set(seeds) and len(cases) == 2 * len(seeds)
    assert all(c.planner == "whca_star" and c.condition == "hmm_risk" and c.fleet_size == 4
               and c.max_steps == 700 and c.policy in ("nearest", "risk_aware") for c in cases)


def test_diagnostics_replay_counts_are_consistent_with_the_runner():
    from mapf_warehouse.experiments.m2_diagnostics import diagnose_case

    for policy in ("risk_aware", "nearest"):
        config = EpisodeConfig(map_name="small", policy=policy, seed=CHECK_SEEDS[1],
                               arrival_rate=0.25, warmup_steps=10, measurement_steps=90,
                               max_steps=100, risk_model_path=RISK_MODEL)
        row = diagnose_case(config)
        frozen = run_episode(config)["metrics"]
        assert row["total_reward"] == frozen["total_reward"]
        assert row["tasks_completed"] == frozen["tasks_completed"]
        assert row["ticks"] == (row["ticks_empty_queue"] + row["forced_waits"]
                                + row["assignable_decisions"])
        assert row["real_choices"] <= row["assignable_decisions"] == row["assignments"]
        assert row["voluntary_waits"] == 0
        agree = "agree_risk_aware" if policy == "risk_aware" else "agree_nearest"
        assert row[agree] == row["assignable_decisions"]
        if policy == "nearest":
            assert row["extra_pickup_distance"] == 0
        assert 0.0 <= row["utilisation_measurement"] <= 1.0


@pytest.mark.parametrize("bad_theta", [
    np.full(len(PARAMETER_NAMES), np.nan),
    np.full(len(PARAMETER_NAMES), np.inf),
    np.zeros((len(PARAMETER_NAMES), 1)),
    np.zeros(len(PARAMETER_NAMES) - 1),
])
def test_es_rejects_corrupt_parameters_without_changing_policy(tmp_path, bad_theta):
    agent = ResidualEvolutionStrategy(seed=7)
    agent.theta[:] = np.arange(len(PARAMETER_NAMES)) / 100
    checkpoint = tmp_path / "es.npz"
    agent.save(checkpoint)
    with np.load(checkpoint, allow_pickle=False) as saved:
        payload = dict(saved)
    payload["theta"] = bad_theta
    np.savez_compressed(checkpoint, **payload)
    before = agent.theta.copy()
    with pytest.raises(ValueError, match="checkpoint theta"):
        agent.load(checkpoint)
    np.testing.assert_array_equal(agent.theta, before)
