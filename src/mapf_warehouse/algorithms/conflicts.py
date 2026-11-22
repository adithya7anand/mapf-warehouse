
from dataclasses import dataclass

from mapf_warehouse.models import Position


@dataclass(frozen=True)
class Conflict:
    """A collision between two agents at a particular time step."""

    conflict_type: str
    agent1: str
    agent2: str
    timestep: int
    position: Position | None = None


def detect_conflicts(
    paths: dict[str, list[Position]],
) -> list[Conflict]:
    """Detect vertex and edge-swap conflicts in time-indexed paths.

    Paths are lists of grid positions. Index 0 is the starting position.
    Agents that finish early are assumed to remain at their goal.
    """
    if not paths:
        return []

    for agent_id, path in paths.items():
        if not path:
            raise ValueError(f"Path for {agent_id} cannot be empty.")

    max_length = max(len(path) for path in paths.values())
    agent_ids = list(paths)

    # Precompute positions, including goal occupancy after a path ends.
    positions = {
        agent_id: [
            path[min(timestep, len(path) - 1)]
            for timestep in range(max_length)
        ]
        for agent_id, path in paths.items()
    }

    conflicts: list[Conflict] = []

    # Check vertex conflicts at every timestep.
    for timestep in range(max_length):
        for i, agent1 in enumerate(agent_ids):
            pos1 = positions[agent1][timestep]

            for agent2 in agent_ids[i + 1:]:
                pos2 = positions[agent2][timestep]

                if pos1 == pos2:
                    conflicts.append(
                        Conflict(
                            conflict_type="vertex",
                            agent1=agent1,
                            agent2=agent2,
                            timestep=timestep,
                            position=pos1,
                        )
                    )

    # Check edge-swap conflicts between consecutive timesteps.
    for timestep in range(max_length - 1):
        for i, agent1 in enumerate(agent_ids):
            a1_now = positions[agent1][timestep]
            a1_next = positions[agent1][timestep + 1]

            for agent2 in agent_ids[i + 1:]:
                a2_now = positions[agent2][timestep]
                a2_next = positions[agent2][timestep + 1]

                if a1_now == a2_next and a2_now == a1_next:
                    conflicts.append(
                        Conflict(
                            conflict_type="edge_swap",
                            agent1=agent1,
                            agent2=agent2,
                            timestep=timestep,
                        )
                    )

    return conflicts
