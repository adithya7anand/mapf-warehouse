from dataclasses import dataclass

from mapf_warehouse.models.warehouse import Position, Warehouse


@dataclass(frozen=True)
class Agent:
    """A robot with a unique identifier, start, and goal."""

    agent_id: str
    start: Position
    goal: Position

    def validate(self, warehouse: Warehouse) -> None:
        """Validate the robot's identity and positions."""
        if not self.agent_id.strip():
            raise ValueError("Agent ID cannot be empty.")

        if not warehouse.is_valid(self.start):
            raise ValueError(
                f"Invalid start position for {self.agent_id}: {self.start}"
            )

        if not warehouse.is_valid(self.goal):
            raise ValueError(f"Invalid goal position for {self.agent_id}: {self.goal}")
