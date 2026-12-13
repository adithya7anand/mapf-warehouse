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
    """Features for one robot paired with the oldest pending task.

    ``pickup_path_risk_max`` is the largest estimated risk on the same pickup
    path (start cell excluded). Only the v2 learners read it; the v1 learners
    and both greedy rules use the first three fields.
    """

    robot_id: str
    pickup_path_distance: float
    pickup_path_risk_sum: float
    robot_idle_time: float
    pickup_path_risk_max: float = 0.0

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            self.pickup_path_distance,
            self.pickup_path_risk_sum,
            self.robot_idle_time,
        )


@dataclass(frozen=True)
class BusyRobotFeatures:
    """Dispatcher-side progress of one busy robot.

    Both numbers are static shortest-path lengths that ignore congestion and
    other robots: ``time_to_free`` is the distance still to travel on the
    robot's current task, and ``free_to_pickup`` is the distance from that
    task's delivery cell (where the robot becomes free) to the oldest queued
    task's pickup (0 when the queue is empty).
    """

    robot_id: str
    time_to_free: float
    free_to_pickup: float

    @property
    def pickup_eta(self) -> float:
        """Earliest tick offset at which this robot could reach the pickup."""
        return self.time_to_free + self.free_to_pickup


@dataclass(frozen=True)
class DecisionExtras:
    """Extra policy-visible facts used by the v2 learners.

    Built only from the dispatcher's own records (the queue, robot positions
    and assigned tasks), static map distances and the estimated risk map. It
    never reads the hidden congestion state.
    """

    map_diameter: float
    task_age: float
    task_trip_distance: float
    busy_robots: tuple[BusyRobotFeatures, ...]


@dataclass(frozen=True)
class AssignmentDecisionContext:
    """Shared policy input containing the state, candidates, and legal actions.

    ``extras`` is filled only by environments built with ``rich_context=True``
    (the v2 learners); every other policy ignores it.
    """

    observation: AssignmentObservation
    candidates: tuple[CandidateFeatures, ...]
    valid_actions: tuple[AssignmentAction, ...]
    extras: DecisionExtras | None = None
