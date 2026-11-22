"""Small seeded demonstration of Module 2 assignment policies."""

from statistics import mean

from mapf_warehouse.assignment import (
    NearestRobotGreedy,
    RiskAwareGreedy,
    TabularQLearning,
    TaskAssignmentEnvironment,
    evaluate_policy_episode,
)
from mapf_warehouse.models import Warehouse


def make_environment(seed: int) -> TaskAssignmentEnvironment:
    warehouse = Warehouse(
        rows=6,
        cols=6,
        obstacles={(2, 2), (2, 3), (3, 2), (3, 3)},
    )
    return TaskAssignmentEnvironment(
        warehouse,
        {"robot-0": (0, 0), "robot-1": (5, 5)},
        arrival_rate=0.5,
        arrival_horizon=20,
        candidate_count=2,
        seed=seed,
    )


def main() -> None:
    learner = TabularQLearning(seed=10)
    training_environment = make_environment(seed=10)
    training_returns = [
        learner.train_episode(training_environment) for _ in range(100)
    ]
    print(f"Tabular Q training episodes: {len(training_returns)}")

    policies = {
        "nearest": NearestRobotGreedy(),
        "risk-aware (zero risk input)": RiskAwareGreedy(risk_weight=5.0),
        "tabular Q": learner,
    }
    for name, policy in policies.items():
        results = [
            evaluate_policy_episode(policy, make_environment(seed), seed=seed)
            for seed in (101, 102, 103)
        ]
        print(
            f"{name}: mean reward={mean(row.total_reward for row in results):.2f}, "
            f"mean completed={mean(row.tasks_completed for row in results):.2f}"
        )


if __name__ == "__main__":
    main()
