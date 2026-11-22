"""State and feature records for task-to-robot assignment."""

from dataclasses import dataclass
from typing import TypeAlias

from mapf_warehouse.models import Position
from mapf_warehouse.simulation.task_generator import PickupDeliveryTask


@dataclass(frozen=True)
class WaitAction:
    """Leave the oldest pending task unassigned for this decision."""


@dataclass(frozen=True)
class AssignAction:
    """Assign the oldest pending task to one currently eligible robot."""

    robot_id: str


AssignmentAction: TypeAlias = WaitAction | AssignAction


@dataclass(frozen=True)
class RobotSnapshot:
    """Observable robot state exposed to an assignment policy."""

    robot_id: str
    position: Position
    idle: bool
    idle_time: int
    task_id: str | None


@dataclass(frozen=True)
class AssignmentObservation:
    """Policy-visible state; contains estimated risk, never true congestion."""

    tick: int
    arrival_horizon: int
    pending_tasks: tuple[PickupDeliveryTask, ...]
    robots: tuple[RobotSnapshot, ...]
    global_features: tuple[float, ...]


@dataclass(frozen=True)
class CandidateFeatures:
    """Features for one robot paired with the oldest pending task."""

    robot_id: str
    pickup_path_distance: float
    pickup_path_risk_sum: float
    robot_idle_time: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            self.pickup_path_distance,
            self.pickup_path_risk_sum,
            self.robot_idle_time,
        )


@dataclass(frozen=True)
class AssignmentDecisionContext:
    """Shared policy input containing the state, candidates, and legal actions."""

    observation: AssignmentObservation
    candidates: tuple[CandidateFeatures, ...]
    valid_actions: tuple[AssignmentAction, ...]
