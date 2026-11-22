"""Double-DQN agent using online action selection and target evaluation."""

from typing import Any

from mapf_warehouse.assignment.dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):
    """DQN with Double-DQN bootstrap targets."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["double_dqn"] = True
        super().__init__(**kwargs)


__all__ = ["DoubleDQNAgent"]
