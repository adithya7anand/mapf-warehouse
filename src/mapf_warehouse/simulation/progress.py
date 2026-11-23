"""Operational stalls based on best distance to a robot's current task goal."""

from collections.abc import Mapping
from dataclasses import dataclass

from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.models import Position, Warehouse


@dataclass
class _Progress:
    goal_key: tuple[str, Position]
    distances: dict[Position, int]
    best_distance: int
    streak: int = 0


class StallMonitor:
    """Count stalls, not proven deadlocks; never change execution or reward.

    Progress means a new minimum static BFS distance for the same task/goal.
    Temporary detours and oscillations do not reset the counter. A task/goal
    change resets that robot, and idle robots are excluded. A group stall is
    active when at least two robots have reached the threshold. Events count
    entries into that condition, not every tick it persists.
    """

    def __init__(self, warehouse: Warehouse, threshold: int = 20) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError("stall_threshold must be a positive integer")
        self.warehouse = warehouse
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._robots: dict[str, _Progress] = {}
        self.active = False
        self.events = 0
        self.robot_steps = 0
        self.max_streak = 0

    def observe(
        self,
        goals: Mapping[str, tuple[str, Position]],
        before: Mapping[str, Position],
        after: Mapping[str, Position],
    ) -> dict[str, int | bool]:
        self._robots = {rid: state for rid, state in self._robots.items() if rid in goals}
        stalled = no_progress = 0
        for robot_id, goal_key in goals.items():
            state = self._robots.get(robot_id)
            if state is None or state.goal_key != goal_key:
                distances = distance_map(self.warehouse, goal_key[1])
                state = _Progress(goal_key, distances, distances[before[robot_id]])
                self._robots[robot_id] = state
            current_distance = state.distances[after[robot_id]]
            if current_distance == 0 or current_distance < state.best_distance:
                state.best_distance = current_distance
                state.streak = 0
            else:
                state.streak += 1
            no_progress += state.streak > 0
            stalled += state.streak >= self.threshold
            self.max_streak = max(self.max_streak, state.streak)
        active = stalled >= 2
        event = active and not self.active
        self.active = active
        self.events += event
        self.robot_steps += stalled
        return {
            "stall_event": event,
            "stall_active": active,
            "stall_events": self.events,
            "had_stall": self.events > 0,
            "stalled_robot_count": stalled,
            "stalled_robot_steps": self.robot_steps,
            "no_progress_robot_count": no_progress,
            "max_no_progress_streak": self.max_streak,
            "stall_threshold": self.threshold,
        }
