
import heapq
from itertools import count

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.prioritized_planning import (
    _time_aware_astar,
)
from mapf_warehouse.models import Agent, Position, Warehouse


def pbs(
    warehouse: Warehouse,
    agents: list[Agent],
) -> dict[str, list[Position]] | None:
    """Find conflict-free paths using Priority-Based Search."""
    if not agents:
        return {}

    for agent in agents:
        agent.validate(warehouse)

    agent_ids = [agent.agent_id for agent in agents]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique.")


    # Start with the initial priority order.
    initial_priorities = {
        agent.agent_id: set() for agent in agents
    }
    initial_paths = _plan_paths(
        warehouse,
        agents,
        initial_priorities,
    )
    if initial_paths is None:
        return None

    queue = []
    tie_breaker = count()
    heapq.heappush(
        queue,
        (
            sum(len(path) - 1 for path in initial_paths.values()),
            next(tie_breaker),
            initial_priorities,
            initial_paths,
        ),
    )

    visited = set()

    while queue:
        _, _, priorities, paths = heapq.heappop(queue)

        signature = _priority_signature(priorities)
        if signature in visited:
            continue
        visited.add(signature)

        conflicts = detect_conflicts(paths)
        if not conflicts:
            return paths

        conflict = conflicts[0]
        agent1 = conflict.agent1
        agent2 = conflict.agent2

        for higher, lower in (
            (agent1, agent2),
            (agent2, agent1),
        ):
            new_priorities = {
                agent_id: set(higher_agents)
                for agent_id, higher_agents in priorities.items()
            }

            new_priorities[lower].add(higher)

            if _has_cycle(new_priorities):
                continue

            replanned = _plan_paths(
                warehouse,
                agents,
                new_priorities,
            )
            if replanned is None:
                continue

            cost = sum(len(path) - 1 for path in replanned.values())
            heapq.heappush(
                queue,
                (
                    cost,
                    next(tie_breaker),
                    new_priorities,
                    replanned,
                ),
            )

    return None


def _plan_paths(
    warehouse: Warehouse,
    agents: list[Agent],
    priorities: dict[str, set[str]],
) -> dict[str, list[Position]] | None:
    """Plan agents in an order consistent with their priorities."""
    agent_by_id = {agent.agent_id: agent for agent in agents}
    planned: dict[str, list[Position]] = {}
    remaining = set(agent_by_id)

    while remaining:
        ready = sorted(
            agent_id
            for agent_id in remaining
            if priorities[agent_id].issubset(planned)
        )
        if not ready:
            return None

        for agent_id in ready:
            path = _time_aware_astar(
                warehouse,
                agent_by_id[agent_id],
                planned,
            )
            if path is None:
                return None
            planned[agent_id] = path
            remaining.remove(agent_id)

    return planned


def _priority_signature(
    priorities: dict[str, set[str]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Create a stable signature for a priority relationship graph."""
    return tuple(
        (agent_id, tuple(sorted(higher_agents)))
        for agent_id, higher_agents in sorted(priorities.items())
    )


def _has_cycle(priorities: dict[str, set[str]]) -> bool:
    """Return True if the priority relationships contain a cycle."""
    visited = set()
    active = set()

    def visit(agent_id: str) -> bool:
        if agent_id in active:
            return True
        if agent_id in visited:
            return False

        active.add(agent_id)
        for higher in priorities[agent_id]:
            if visit(higher):
                return True
        active.remove(agent_id)
        visited.add(agent_id)
        return False

    return any(visit(agent_id) for agent_id in priorities)
