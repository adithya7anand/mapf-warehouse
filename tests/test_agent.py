import pytest

from mapf_warehouse.models.agent import Agent
from mapf_warehouse.models.warehouse import Warehouse


def test_valid_agent():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agent = Agent(agent_id="R1", start=(0, 0), goal=(4, 4))

    agent.validate(warehouse)


def test_empty_agent_id_is_rejected():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agent = Agent(agent_id=" ", start=(0, 0), goal=(4, 4))

    with pytest.raises(ValueError, match="Agent ID"):
        agent.validate(warehouse)


def test_blocked_start_is_rejected():
    warehouse = Warehouse(rows=5, cols=5, obstacles={(0, 0)})
    agent = Agent(agent_id="R1", start=(0, 0), goal=(4, 4))

    with pytest.raises(ValueError, match="start position"):
        agent.validate(warehouse)


def test_invalid_goal_is_rejected():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())
    agent = Agent(agent_id="R1", start=(0, 0), goal=(5, 4))

    with pytest.raises(ValueError, match="goal position"):
        agent.validate(warehouse)
