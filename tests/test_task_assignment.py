"""Tests for the Module 2 task generator and assignment environment."""

import numpy as np
import pytest

import mapf_warehouse.assignment.environment as assignment_environment
from mapf_warehouse.assignment import (
    AssignAction,
    DoubleDQNAgent,
    DQNAgent,
    NearestRobotGreedy,
    PolicyEpisodeResult,
    ReplayBuffer,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
    WaitAction,
    evaluate_policy_episode,
)
from mapf_warehouse.assignment.dqn import ReplayTransition
from mapf_warehouse.models import Position, Warehouse
from mapf_warehouse.simulation.task_generator import (
    PickupDeliveryTask,
    PoissonTaskGenerator,
)


@pytest.fixture
def line_warehouse() -> Warehouse:
    return Warehouse(rows=1, cols=6, obstacles=set())


def inject_arrivals(
    environment: TaskAssignmentEnvironment,
    arrivals_by_tick: dict[int, list[PickupDeliveryTask]],
) -> None:
    def generate(tick: int) -> list[PickupDeliveryTask]:
        return arrivals_by_tick.get(tick, [])

    environment._generator.generate = generate  # type: ignore[method-assign]


def task(
    task_id: str,
    pickup: Position,
    delivery: Position,
    arrival_tick: int,
) -> PickupDeliveryTask:
    return PickupDeliveryTask(task_id, pickup, delivery, arrival_tick)


def test_task_generator_replays_identically_for_same_seed(
    line_warehouse: Warehouse,
) -> None:
    first = PoissonTaskGenerator(line_warehouse, arrival_rate=2.5, seed=31)
    second = PoissonTaskGenerator(line_warehouse, arrival_rate=2.5, seed=31)

    assert [first.generate(tick) for tick in range(1, 5)] == [
        second.generate(tick) for tick in range(1, 5)
    ]


def test_rolling_whca_execution_moves_robots_without_conflicts(
) -> None:
    warehouse = Warehouse(rows=2, cols=6, obstacles=set())
    environment = TaskAssignmentEnvironment(
        warehouse,
        {"r1": (0, 0), "r2": (1, 5)},
        arrival_rate=0,
        arrival_horizon=2,
        candidate_count=2,
        seed=87,
        rolling_planner="whca_star",
        rolling_window=4,
    )
    inject_arrivals(
        environment,
        {
            1: [task("first", (0, 2), (0, 4), 1)],
            2: [task("second", (1, 3), (1, 1), 2)],
        },
    )

    environment.step(WaitAction())
    environment.step(AssignAction("r1"))
    for _ in range(20):
        action = next(
            (candidate for candidate in environment.valid_actions()
             if isinstance(candidate, AssignAction)),
            WaitAction(),
        )
        transition = environment.step(action)
        positions = [robot.position for robot in transition.observation.robots]
        assert len(positions) == len(set(positions))
        assert transition.info["planning_failed"] is False
        if transition.done:
            break

    assert transition.done
    assert transition.info["completed_task_ids"]


def test_policy_evaluation_counts_rolling_planner_failures(
    line_warehouse: Warehouse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        assignment_environment,
        "plan_whca_window",
        lambda *_args, **_kwargs: None,
    )
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=91,
        rolling_planner="whca_star",
    )

    result = evaluate_policy_episode(
        NearestRobotGreedy(), environment, seed=91, max_steps=5
    )

    assert result.planning_failures == 1


def test_conflicting_task_endpoint_waits_until_active_task_finishes(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=4,
        candidate_count=2,
        seed=89,
        rolling_planner="whca_star",
        rolling_window=4,
    )
    inject_arrivals(
        environment,
        {1: [
            task("first", (0, 3), (0, 4), 1),
            task("same-pickup", (0, 3), (0, 1), 1),
        ]},
    )

    environment.step(WaitAction())
    first = environment.step(AssignAction("r1"))
    assert not first.info["planning_failed"]

    transitions = []
    while not environment.done and len(transitions) < 10:
        action = next(
            (candidate for candidate in environment.valid_actions()
             if isinstance(candidate, AssignAction)),
            WaitAction(),
        )
        transitions.append(environment.step(action))

    assert any(
        transition.info["assigned_task_id"] == "same-pickup"
        for transition in transitions
    )
    assert all(not transition.info["planning_failed"] for transition in transitions)


def test_generated_endpoints_are_distinct_and_reachable(
    line_warehouse: Warehouse,
) -> None:
    generator = PoissonTaskGenerator(line_warehouse, arrival_rate=10, seed=4)

    tasks = generator.generate(arrival_tick=7)

    assert tasks
    for generated in tasks:
        assert generated.pickup != generated.delivery
        assert generated.arrival_tick == 7


@pytest.mark.parametrize("arrival_rate", [-1.0, float("inf")])
def test_generator_rejects_invalid_arrival_rate(
    line_warehouse: Warehouse,
    arrival_rate: float,
) -> None:
    with pytest.raises(ValueError, match="arrival_rate"):
        PoissonTaskGenerator(line_warehouse, arrival_rate=arrival_rate)


def test_generator_rejects_positive_arrivals_without_a_valid_pair() -> None:
    warehouse = Warehouse(rows=1, cols=1, obstacles=set())

    with pytest.raises(ValueError, match="two mutually reachable cells"):
        PoissonTaskGenerator(warehouse, arrival_rate=0.2, seed=1)


def test_wait_is_always_valid_and_empty_episode_finishes(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=2,
    )

    assert environment.valid_actions() == (WaitAction(),)
    transition = environment.step(WaitAction())
    assert transition.done
    assert transition.reward == 0


def test_fifo_oldest_task_and_wait_are_actionable(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=2,
        candidate_count=1,
        seed=3,
    )
    inject_arrivals(
        environment,
        {
            1: [
                task("old", (0, 2), (0, 3), 1),
                task("new", (0, 1), (0, 4), 1),
            ]
        },
    )
    environment.step(WaitAction())

    assert [item.task_id for item in environment.observation().pending_tasks] == [
        "old", "new"
    ]
    assert environment.valid_actions() == (AssignAction("r1"), WaitAction())

    transition = environment.step(AssignAction("r1"))
    assert transition.info["assigned_task_id"] == "old"
    assert [item.task_id for item in transition.observation.pending_tasks] == [
        "new"
    ]


def test_busy_robots_are_masked_and_task_assigned_only_once(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=2,
        seed=4,
    )
    inject_arrivals(
        environment,
        {
            1: [
                task("first", (0, 1), (0, 3), 1),
                task("second", (0, 2), (0, 4), 1),
            ]
        },
    )
    environment.step(WaitAction())

    assigned = environment.step(AssignAction("r1"))

    assert assigned.info["assigned_task_id"] == "first"
    assert assigned.observation.robots[0].idle is False
    assert environment.valid_actions() == (AssignAction("r2"), WaitAction())
    with pytest.raises(ValueError, match="invalid action"):
        environment.step(AssignAction("r1"))

    environment.step(AssignAction("r2"))
    assert environment._assigned_task_ids == {"first", "second"}


def test_candidate_features_include_pickup_distance_risk_and_idle_time(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=2,
        seed=5,
        risk_at=lambda _position: 0.25,
    )
    inject_arrivals(
        environment,
        {1: [task("t", (0, 2), (0, 4), 1)]},
    )
    environment.step(WaitAction())

    features = {row.robot_id: row for row in environment.candidate_features()}

    assert features["r1"].pickup_path_distance == 2
    assert features["r1"].pickup_path_risk_sum == pytest.approx(0.5)
    assert features["r1"].robot_idle_time == 1
    assert features["r2"].pickup_path_distance == 3


def test_static_risk_summary_cache_matches_and_refreshes(
    line_warehouse: Warehouse,
) -> None:
    risk = {(0, col): 0.0 for col in range(line_warehouse.cols)}
    risk[(0, 1)] = 0.5
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        risk_at=lambda position: risk[position],
        cache_static_risk_summary=True,
    )
    expected = sum(risk.values()) / len(risk)
    assert environment.observation().global_features[-1] == pytest.approx(expected)

    risk[(0, 1)] = 1.0
    assert environment.observation().global_features[-1] == pytest.approx(expected)
    refreshed = environment.refresh_risk_summary()
    assert refreshed == pytest.approx(sum(risk.values()) / len(risk))
    assert environment.observation().global_features[-1] == pytest.approx(refreshed)


def test_dynamic_risk_summary_is_recomputed_each_observation(
    line_warehouse: Warehouse,
) -> None:
    value = 0.0
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        risk_at=lambda _position: value,
    )
    first = environment.observation().global_features[-1]
    value = 0.5
    second = environment.observation().global_features[-1]
    assert first == 0.0
    assert second == pytest.approx(0.5)


def test_dqn_potential_shaping_uses_discount_and_zero_terminal_potential(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=15,
    )
    inject_arrivals(environment, {1: [task("shape", (0, 1), (0, 2), 1)]})
    before = environment.decision_context()
    arrived = environment.step(WaitAction())
    queued = environment.decision_context()
    agent = DQNAgent(
        hidden_size=4,
        batch_size=1,
        replay_capacity=4,
        discount=0.5,
        shaping_potential=lambda context: -float(
            len(context.observation.pending_tasks)
            + sum(not robot.idle for robot in context.observation.robots)
        ),
        seed=16,
    )

    assert agent._training_reward(
        arrived.reward, before, queued, done=False
    ) == pytest.approx(arrived.reward - 0.5)

    assigned = environment.step(AssignAction("r1"))
    busy = environment.decision_context()
    assert not assigned.done
    completed = environment.step(WaitAction())
    drained = environment.decision_context()
    assert completed.done
    assert agent._training_reward(
        completed.reward, busy, drained, done=True
    ) == pytest.approx(completed.reward + 1.0)


def test_assignment_drains_episode_and_rewards_unfinished_work(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=6,
    )
    inject_arrivals(
        environment,
        {1: [task("t", (0, 1), (0, 3), 1)]},
    )
    environment.step(WaitAction())
    environment.step(AssignAction("r1"))

    first_drain_tick = environment.step(WaitAction())
    assert not first_drain_tick.done
    assert first_drain_tick.reward == -1
    completed = environment.step(WaitAction())

    assert completed.done
    assert completed.info["completed_task_ids"] == ("t",)
    assert completed.info["sojourn_time"] == 3
    assert completed.reward == -1
    assert completed.info["unfinished_count"] == 0
    assert completed.observation.robots[0].position == (0, 3)
    with pytest.raises(RuntimeError, match="episode is complete"):
        environment.step(WaitAction())


def test_reward_is_one_per_active_tick_through_completion_tick() -> None:
    warehouse = Warehouse(rows=1, cols=8, obstacles=set())
    environment = TaskAssignmentEnvironment(
        warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=5,
        candidate_count=1,
        seed=12,
    )
    inject_arrivals(
        environment,
        {5: [task("t", (0, 3), (0, 7), 5)]},
    )

    for _ in range(5):
        environment.step(WaitAction())
    assert environment.tick == 5

    transition = environment.step(AssignAction("r1"))
    while not transition.info["completed_task_ids"]:
        transition = environment.step(WaitAction())

    assert environment.tick == 12
    assert transition.reward == -1
    assert transition.info["sojourn_time"] == 7
    assert transition.info["unfinished_count"] == 0


def test_policy_evaluation_reports_measured_sojourn_and_throughput(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=13,
    )
    inject_arrivals(
        environment,
        {1: [task("measured", (0, 1), (0, 3), 1)]},
    )

    result = evaluate_policy_episode(
        NearestRobotGreedy(), environment, seed=13
    )

    assert result.tasks_completed == 1
    assert result.total_sojourn_time == 3
    assert result.mean_service_time == pytest.approx(3.0)
    assert result.throughput_per_tick == pytest.approx(1 / result.steps)
    assert not result.truncated


def test_reset_replays_task_arrivals_and_robot_state(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=3,
        arrival_horizon=2,
        candidate_count=1,
        seed=19,
    )
    first = environment.step(WaitAction())

    observation = environment.reset(seed=19)
    replay = environment.step(WaitAction())

    assert observation.tick == 0
    assert replay.info["arrived_task_ids"] == first.info["arrived_task_ids"]
    assert replay.observation.pending_tasks == first.observation.pending_tasks
    assert replay.reward == first.reward


def test_environment_validates_robot_starts(line_warehouse: Warehouse) -> None:
    with pytest.raises(ValueError, match="unique"):
        TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (0, 0), "r2": (0, 0)},
            arrival_rate=0,
            arrival_horizon=1,
            candidate_count=1,
        )


def test_greedy_policies_use_shared_context_and_wait_when_no_candidates(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=2,
        seed=7,
    )
    inject_arrivals(
        environment,
        {1: [task("t", (0, 2), (0, 4), 1)]},
    )
    environment.step(WaitAction())
    context = environment.decision_context()

    assert NearestRobotGreedy().select_action(context) == AssignAction("r1")
    assert RiskAwareGreedy(risk_weight=2).select_action(context) == AssignAction(
        "r1"
    )

    environment.step(AssignAction("r1"))
    empty_context = environment.decision_context()
    assert NearestRobotGreedy().select_action(empty_context) == WaitAction()


def test_decision_context_reuses_candidate_paths(
    line_warehouse: Warehouse,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mapf_warehouse.assignment import environment as assignment_environment

    original_astar = assignment_environment.astar
    calls = 0

    def counted_astar(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_astar(*args, **kwargs)

    monkeypatch.setattr(assignment_environment, "astar", counted_astar)
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=2,
        seed=72,
    )
    inject_arrivals(environment, {1: [task("cached", (0, 2), (0, 4), 1)]})
    environment.step(WaitAction())

    context = environment.decision_context()
    assert len(context.candidates) == 2
    assert calls == 2
    environment.valid_actions()
    environment.candidate_features()
    assert calls == 2

    environment.step(AssignAction("r1"))
    assert calls == 3  # two candidate paths plus the delivery-leg path


def test_risk_aware_greedy_can_choose_a_farther_safer_robot(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=2,
        seed=8,
        risk_at=lambda position: 0.9 if position == (0, 1) else 0.0,
    )
    inject_arrivals(
        environment,
        {1: [task("t", (0, 2), (0, 4), 1)]},
    )
    environment.step(WaitAction())
    context = environment.decision_context()

    assert NearestRobotGreedy().select_action(context) == AssignAction("r1")
    assert RiskAwareGreedy(risk_weight=2).select_action(context) == AssignAction(
        "r2"
    )


def test_tabular_q_learning_trains_and_replays_deterministically(
    line_warehouse: Warehouse,
) -> None:
    def make_environment() -> TaskAssignmentEnvironment:
        return TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (0, 0), "r2": (0, 5)},
            arrival_rate=1.5,
            arrival_horizon=3,
            candidate_count=2,
            seed=10,
        )

    first = TabularQLearning(seed=42)
    second = TabularQLearning(seed=42)
    first_returns = [first.train_episode(make_environment()) for _ in range(3)]
    second_returns = [second.train_episode(make_environment()) for _ in range(3)]

    assert first_returns == second_returns
    assert first.q_values == second.q_values
    assert first.steps > 0
    assert first.epsilon < 1.0


def test_q_learning_masks_actions_and_rejects_invalid_updates(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=11,
    )
    context = environment.decision_context()
    learner = TabularQLearning(seed=12)
    assert learner.select_action(context, explore=True) == WaitAction()
    with pytest.raises(ValueError, match="invalid action"):
        learner.update(
            context,
            AssignAction("r1"),
            reward=0,
            next_context=context,
            done=False,
        )


def test_policy_evaluation_is_reproducible_and_policy_state_has_no_truth(
    line_warehouse: Warehouse,
) -> None:
    def make_environment() -> TaskAssignmentEnvironment:
        return TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (0, 0), "r2": (0, 5)},
            arrival_rate=1.2,
            arrival_horizon=3,
            candidate_count=2,
            seed=20,
        )

    policy = NearestRobotGreedy()
    first = evaluate_policy_episode(policy, make_environment(), seed=71)
    second = evaluate_policy_episode(policy, make_environment(), seed=71)

    assert isinstance(first, PolicyEpisodeResult)
    assert first == second
    assert not first.truncated
    assert first.tasks_remaining == 0
    observation = make_environment().observation()
    assert not hasattr(observation, "hidden_states")
    assert not hasattr(observation, "true_congestion")


def test_policy_evaluation_reports_remaining_work_when_capped(
    line_warehouse: Warehouse,
) -> None:
    class AlwaysWait:
        def select_action(self, context, *, explore: bool = False):
            del context, explore
            return WaitAction()

    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=73,
    )
    inject_arrivals(environment, {1: [task("pending", (0, 1), (0, 2), 1)]})
    result = evaluate_policy_episode(AlwaysWait(), environment, seed=73, max_steps=2)

    assert result.truncated
    assert result.tasks_assigned == 0
    assert result.tasks_completed == 0
    assert result.tasks_remaining == 1


def test_dqn_action_mask_and_separate_wait_score(
    line_warehouse: Warehouse,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=25,
    )
    agent = DQNAgent(hidden_size=8, batch_size=1, replay_capacity=4, seed=26)
    context = environment.decision_context()

    assert tuple(agent.action_values(context)) == ("wait",)
    assert agent.select_action(context) == WaitAction()

    inject_arrivals(
        environment,
        {1: [task("t", (0, 2), (0, 4), 1)]},
    )
    environment.step(WaitAction())
    candidate_context = environment.decision_context()
    values = agent.action_values(candidate_context)
    assert set(values) == {"assign:r1", "wait"}
    assert agent.select_action(candidate_context) in candidate_context.valid_actions


def _target_test_transition() -> ReplayTransition:
    return ReplayTransition(
        state_global=np.zeros(7, dtype=np.float32),
        state_candidates={"r1": np.zeros(3, dtype=np.float32)},
        valid_actions=("assign:r1", "wait"),
        action="wait",
        reward=1.0,
        next_global=np.zeros(7, dtype=np.float32),
        next_candidates={
            "r1": np.asarray([0.2, 0.0, 0.0], dtype=np.float32)
        },
        next_valid_actions=("assign:r1", "wait"),
        done=False,
    )


def test_dqn_and_double_dqn_use_their_expected_bootstrap_targets() -> None:
    class FirstFeatureNetwork:
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def predict(self, inputs: np.ndarray) -> np.ndarray:
            return np.asarray([self.scale * np.atleast_2d(inputs)[0, 7]])

    class ConstantNetwork:
        def __init__(self, value: float) -> None:
            self.value = value

        def predict(self, _inputs: np.ndarray) -> np.ndarray:
            return np.asarray([self.value])

    dqn = DQNAgent(
        hidden_size=4, batch_size=1, replay_capacity=4, discount=0.5, seed=27
    )
    dqn.target_candidate = FirstFeatureNetwork(10)  # type: ignore[assignment]
    dqn.target_wait = ConstantNetwork(4)  # type: ignore[assignment]
    assert dqn._bellman_target(_target_test_transition()) == pytest.approx(3.0)

    double = DoubleDQNAgent(
        hidden_size=4, batch_size=1, replay_capacity=4, discount=0.5, seed=28
    )
    double.online_candidate = FirstFeatureNetwork(20)  # type: ignore[assignment]
    double.online_wait = ConstantNetwork(3)  # type: ignore[assignment]
    double.target_candidate = FirstFeatureNetwork(5)  # type: ignore[assignment]
    double.target_wait = ConstantNetwork(100)  # type: ignore[assignment]
    assert double._bellman_target(_target_test_transition()) == pytest.approx(1.5)


def test_replay_buffer_is_bounded_and_seeded() -> None:
    transitions = [
        ReplayTransition(
            state_global=np.zeros(7),
            state_candidates={},
            valid_actions=("wait",),
            action="wait",
            reward=float(index),
            next_global=np.zeros(7),
            next_candidates={},
            next_valid_actions=("wait",),
            done=True,
        )
        for index in range(3)
    ]
    first = ReplayBuffer(capacity=2, seed=29)
    second = ReplayBuffer(capacity=2, seed=29)
    for transition in transitions:
        first.add(transition)
        second.add(transition)

    assert len(first) == 2
    assert [item.reward for item in first.sample(2)] == [
        item.reward for item in second.sample(2)
    ]


def test_dqn_trains_and_checkpoint_restores_deterministic_inference(
    line_warehouse: Warehouse,
    tmp_path,
) -> None:
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=1.0,
        arrival_horizon=2,
        candidate_count=2,
        seed=30,
    )
    agent = DoubleDQNAgent(
        hidden_size=8,
        batch_size=2,
        replay_capacity=16,
        target_update_frequency=1,
        seed=31,
    )
    total_reward = agent.train_episode(environment, seed=32)
    assert np.isfinite(total_reward)
    assert agent.updates > 0

    context = environment.decision_context()
    expected = agent.action_values(context)
    assert agent.action_values(context, target=True) == expected
    checkpoint = tmp_path / "double_dqn.npz"
    agent.save(checkpoint)
    restored = DoubleDQNAgent(
        hidden_size=8,
        batch_size=2,
        replay_capacity=16,
        target_update_frequency=1,
        seed=99,
    )
    restored.load(checkpoint)

    assert restored.action_values(context) == expected
    assert restored.select_action(context) == agent.select_action(context)

    with pytest.raises(ValueError, match="invalid start"):
        TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (2, 0)},
            arrival_rate=0,
            arrival_horizon=1,
            candidate_count=1,
        )


# ---------------------------------------------------------------------------
# D3 — DQN acceptance tests
# ---------------------------------------------------------------------------


def test_dqn_train_episode_populates_replay_and_returns_finite_reward(
    line_warehouse: Warehouse,
) -> None:
    """train_episode stores transitions and returns a finite cumulative reward."""
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=1.0,
        arrival_horizon=3,
        candidate_count=2,
        seed=40,
    )
    agent = DQNAgent(
        hidden_size=8,
        batch_size=2,
        replay_capacity=32,
        seed=41,
    )

    reward = agent.train_episode(environment, seed=40)

    assert np.isfinite(reward)
    assert len(agent.replay) > 0


def test_target_network_lags_online_network_until_sync(
    line_warehouse: Warehouse,
) -> None:
    """After updates that have not yet hit target_update_frequency, online and
    target weights must differ; after a sync they must match."""
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 5)},
        arrival_rate=1.5,
        arrival_horizon=4,
        candidate_count=2,
        seed=42,
    )
    # Use a large target_update_frequency so the first sync does not happen
    # automatically during the episode.
    agent = DQNAgent(
        hidden_size=8,
        batch_size=2,
        replay_capacity=64,
        target_update_frequency=10_000,
        seed=43,
    )
    agent.train_episode(environment, seed=42)

    # After training without a sync, online and target weights should differ.
    assert agent.updates > 0
    online_w1 = agent.online_candidate.w1.copy()
    target_w1 = agent.target_candidate.w1.copy()
    assert not np.allclose(online_w1, target_w1), (
        "online and target weights are identical — target is not lagging"
    )

    # After an explicit sync they must match exactly.
    agent._sync_target()
    assert np.allclose(agent.online_candidate.w1, agent.target_candidate.w1)
    assert np.allclose(agent.online_wait.w1, agent.target_wait.w1)


def test_double_dqn_bootstrap_differs_from_standard_dqn_on_same_batch(
    line_warehouse: Warehouse,
) -> None:
    """On a batch where the online network's greedy choice differs from the
    target network's greedy choice, Double-DQN and standard DQN must produce
    different Bellman targets."""
    # Build a transition where online and target disagree on which action is best.
    # Use next_candidates so assign is always a valid action.
    transition = ReplayTransition(
        state_global=np.zeros(7, dtype=np.float32),
        state_candidates={"r1": np.zeros(3, dtype=np.float32)},
        valid_actions=("assign:r1", "wait"),
        action="wait",
        reward=0.0,
        next_global=np.zeros(7, dtype=np.float32),
        next_candidates={"r1": np.zeros(3, dtype=np.float32)},
        next_valid_actions=("assign:r1", "wait"),
        done=False,
    )

    standard = DQNAgent(
        hidden_size=4, batch_size=1, replay_capacity=4, discount=1.0, seed=50
    )
    double = DoubleDQNAgent(
        hidden_size=4, batch_size=1, replay_capacity=4, discount=1.0, seed=50
    )

    # Force online and target networks to disagree:
    # online prefers "wait" (high wait score, low candidate score)
    # target gives "assign" a higher score than "wait"
    class HighWaitOnline:
        def predict(self, inputs: np.ndarray) -> np.ndarray:
            return np.asarray([5.0])  # assign score

    class LowWaitOnline:
        def predict(self, inputs: np.ndarray) -> np.ndarray:
            return np.asarray([10.0])  # wait score — online prefers wait

    class HighAssignTarget:
        def predict(self, inputs: np.ndarray) -> np.ndarray:
            return np.asarray([20.0])  # assign score on target

    class LowWaitTarget:
        def predict(self, inputs: np.ndarray) -> np.ndarray:
            return np.asarray([1.0])  # wait score on target

    for agent in (standard, double):
        agent.online_candidate = HighWaitOnline()  # type: ignore[assignment]
        agent.online_wait = LowWaitOnline()  # type: ignore[assignment]
        agent.target_candidate = HighAssignTarget()  # type: ignore[assignment]
        agent.target_wait = LowWaitTarget()  # type: ignore[assignment]

    standard_target = standard._bellman_target(transition)
    double_target = double._bellman_target(transition)

    # Standard DQN: max over target values = max(20, 1) = 20; reward=0 + 1*20 = 20
    assert standard_target == pytest.approx(20.0)
    # Double DQN: online selects "wait" (10 > 5); target scores "wait" = 1;
    # reward=0 + 1*1 = 1
    assert double_target == pytest.approx(1.0)
    assert standard_target != double_target



def test_congested_move_delays_without_exposing_truth_to_policy(line_warehouse):
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=101,
        true_state_at=lambda _position: "CONGESTED",
        congestion_delay_probability=1.0,
    )
    inject_arrivals(environment, {1: [task("delay", (0, 1), (0, 2), 1)]})
    environment.step(WaitAction())
    transition = environment.step(AssignAction("r1"))

    assert transition.observation.robots[0].position == (0, 0)
    assert transition.info["movement_delays"] == 1
    assert transition.reward == -1.0
    assert "true_state_at" not in transition.observation.__dataclass_fields__


def test_blocked_target_cannot_be_entered_but_robot_can_leave_blocked_origin(
    line_warehouse,
):
    blocked = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=102,
        true_state_at=lambda position: "BLOCKED" if position == (0, 1) else "FREE",
    )
    inject_arrivals(blocked, {1: [task("blocked", (0, 1), (0, 2), 1)]})
    blocked.step(WaitAction())
    result = blocked.step(AssignAction("r1"))
    assert result.observation.robots[0].position == (0, 0)
    assert result.info["blocked_move_attempts"] == 1

    leaving = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=103,
        true_state_at=lambda position: "BLOCKED" if position == (0, 0) else "FREE",
    )
    inject_arrivals(leaving, {1: [task("leave", (0, 1), (0, 2), 1)]})
    leaving.step(WaitAction())
    result = leaving.step(AssignAction("r1"))
    assert result.observation.robots[0].position == (0, 1)


def test_execution_resolver_rejects_edge_swap(line_warehouse):
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0), "r2": (0, 1)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=104,
    )

    resolved, diagnostics = environment._resolve_execution(
        {"r1": (0, 1), "r2": (0, 0)}
    )

    assert resolved == {"r1": (0, 0), "r2": (0, 1)}
    assert diagnostics["execution_conflicts"] == 1


def test_delay_probability_must_be_valid(line_warehouse):
    with pytest.raises(ValueError, match="congestion_delay_probability"):
        TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (0, 0)},
            arrival_rate=0,
            arrival_horizon=1,
            candidate_count=1,
            congestion_delay_probability=1.1,
        )



def test_shared_simulation_wires_sparse_sensing_and_hidden_execution_state(
    line_warehouse,
):
    from mapf_warehouse.simulation.environment import SimulationEnvironment

    simulation = SimulationEnvironment(line_warehouse, seed=105)
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=105,
        simulation=simulation,
        congestion_delay_probability=0.0,
    )
    inject_arrivals(environment, {1: [task("shared", (0, 1), (0, 2), 1)]})

    environment.step(WaitAction())
    context = environment.decision_context()
    assert context.observation.robots[0].position == (0, 0)
    assert all(value is None or value in {"CLEAR", "BUSY", "STUCK"}
               for value in simulation.last_observations.values())
    assert simulation.last_observations[(0, 5)] is None
    transition = environment.step(AssignAction("r1"))
    assert transition.observation.robots[0].position in {(0, 0), (0, 1)}
    assert "hidden_states" not in context.observation.__dict__



def test_tabular_training_reports_tick_cap_as_truncated(line_warehouse):
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=2,
        candidate_count=1,
        seed=106,
    )
    inject_arrivals(environment, {1: [task("capped", (0, 5), (0, 4), 1)]})
    learner = TabularQLearning(seed=107, epsilon=0.0, epsilon_min=0.0)

    learner.train_episode(environment, seed=106, max_steps=2)

    assert not environment.done
    assert learner.last_episode_truncated



def test_shared_simulation_applies_configured_delay_with_hmm_risk(line_warehouse):
    from mapf_warehouse.probabilistic.hmm import HMMModel
    from mapf_warehouse.simulation.environment import SimulationEnvironment

    model = HMMModel(
        initial=(0.0, 1.0, 0.0),
        transition=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        emission=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
    )
    segments = {(0, col): "aisle" for col in range(line_warehouse.cols)}
    simulation = SimulationEnvironment(
        line_warehouse, seed=108, model=model, cell_to_segment=segments
    )
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=1,
        candidate_count=1,
        seed=108,
        simulation=simulation,
        congestion_delay_probability=1.0,
        rolling_planner="whca_star",
        planning_risk_weight=1.0,
    )
    inject_arrivals(environment, {1: [task("congested", (0, 1), (0, 3), 1)]})

    environment.step(WaitAction())
    transition = environment.step(AssignAction("r1"))

    assert simulation.step_number == 2
    assert simulation.last_hidden_states[(0, 1)] == "CONGESTED"
    assert transition.info["movement_delays"] == 1
    assert transition.observation.robots[0].position == (0, 0)
    assert transition.observation.global_features[-1] > 0.0


def test_shared_simulation_caches_current_full_map_risk_mean(line_warehouse):
    from mapf_warehouse.simulation.environment import SimulationEnvironment

    segments = {(0, col): f"aisle-{col}" for col in range(line_warehouse.cols)}
    simulation = SimulationEnvironment(
        line_warehouse, seed=110, cell_to_segment=segments
    )
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=2,
        candidate_count=1,
        seed=110,
        simulation=simulation,
    )

    transition = environment.step(WaitAction())
    expected = sum(
        simulation.risk_map.risk(position)
        for position in segments
    ) / len(segments)
    assert transition.observation.global_features[-1] == pytest.approx(expected)
    assert environment._cached_mean_risk == pytest.approx(expected)



def test_no_risk_override_does_not_leak_simulation_risk_into_global_feature(
    line_warehouse,
):
    from mapf_warehouse.simulation.environment import SimulationEnvironment

    segments = {(0, col): f"aisle-{col}" for col in range(line_warehouse.cols)}
    simulation = SimulationEnvironment(
        line_warehouse, seed=111, cell_to_segment=segments
    )
    environment = TaskAssignmentEnvironment(
        line_warehouse,
        {"r1": (0, 0)},
        arrival_rate=0,
        arrival_horizon=2,
        candidate_count=1,
        seed=111,
        simulation=simulation,
        risk_at=lambda _position: 0.0,
    )

    transition = environment.step(WaitAction())

    assert transition.observation.global_features[-1] == 0.0
    assert environment._cached_mean_risk is None

def test_shared_simulator_full_replay_is_seed_deterministic(line_warehouse):
    from mapf_warehouse.simulation.environment import SimulationEnvironment

    def rollout():
        simulation = SimulationEnvironment(
            line_warehouse, seed=109, missing_probability=0.25
        )
        environment = TaskAssignmentEnvironment(
            line_warehouse,
            {"r1": (0, 0), "r2": (0, 5)},
            arrival_rate=1.2,
            arrival_horizon=2,
            candidate_count=2,
            seed=109,
            simulation=simulation,
            congestion_delay_probability=0.4,
        )
        records = []
        for _ in range(30):
            action = NearestRobotGreedy().select_action(environment.decision_context())
            transition = environment.step(action)
            deterministic_info = {
                key: value
                for key, value in transition.info.items()
                if key != "planning_time_seconds"
            }
            records.append((
                transition.observation,
                transition.reward,
                transition.done,
                deterministic_info,
                simulation.last_observations.copy(),
                simulation.last_hidden_states.copy(),
            ))
            if transition.done:
                break
        return records

    assert rollout() == rollout()
