"""Stall boundaries, detours, reset semantics, and execution diagnostics."""

import pytest

from mapf_warehouse.assignment import (
    AssignAction,
    TaskAssignmentEnvironment,
    WaitAction,
)
from mapf_warehouse.models import Warehouse
from mapf_warehouse.simulation.progress import StallMonitor
from mapf_warehouse.simulation.task_generator import PickupDeliveryTask


def test_stall_counts_threshold_crossing_once_and_excludes_idle_robots():
    monitor = StallMonitor(Warehouse(2, 5, set()), threshold=2)
    positions = {"a": (0, 0), "b": (1, 0), "idle": (0, 4)}
    goals = {"a": ("task-a", (0, 3)), "b": ("task-b", (1, 3))}
    first = monitor.observe(goals, positions, positions)
    assert first["stall_events"] == 0 and first["no_progress_robot_count"] == 2
    second = monitor.observe(goals, positions, positions)
    assert second["stall_event"] and second["stalled_robot_count"] == 2
    third = monitor.observe(goals, positions, positions)
    assert not third["stall_event"] and third["stall_events"] == 1
    assert third["stalled_robot_steps"] == 4
    assert third["max_no_progress_streak"] == 3
    # A new best distance breaks the group condition; later stalling is a new event.
    moved = dict(positions, a=(0, 1))
    assert not monitor.observe(goals, positions, moved)["stall_active"]
    monitor.observe(goals, moved, moved)
    assert monitor.observe(goals, moved, moved)["stall_events"] == 2
    assert monitor.observe({}, moved, moved)["stalled_robot_count"] == 0
    monitor.reset()
    assert monitor.observe({}, moved, moved)["stall_events"] == 0


def test_oscillation_and_detours_do_not_reset_best_distance_streak():
    monitor = StallMonitor(Warehouse(2, 5, set()), threshold=2)
    goals = {"a": ("task", (0, 4))}
    origin, detour = {"a": (0, 1)}, {"a": (1, 1)}
    monitor.observe(goals, origin, detour)
    result = monitor.observe(goals, detour, origin)
    assert result["stalled_robot_count"] == 1
    assert not result["stall_active"]  # a group event requires two busy robots
    progress = monitor.observe(goals, origin, {"a": (0, 2)})
    assert progress["stalled_robot_count"] == 0


def test_task_or_goal_change_resets_streak_and_arrival_is_progress():
    monitor = StallMonitor(Warehouse(1, 5, set()), threshold=1)
    origin = {"a": (0, 1)}
    monitor.observe({"a": ("first", (0, 4))}, origin, origin)
    result = monitor.observe({"a": ("first", (0, 0))}, origin, {"a": (0, 0)})
    assert result["stalled_robot_count"] == 0
    result = monitor.observe({"a": ("second", (0, 4))}, origin, {"a": (0, 2)})
    assert result["stalled_robot_count"] == 0


@pytest.mark.parametrize("threshold", [0, -1, 1.5, True])
def test_invalid_stall_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="stall_threshold"):
        StallMonitor(Warehouse(1, 2, set()), threshold)


def test_environment_reports_stalls_separately_from_planner_failure_and_collisions():
    warehouse = Warehouse(2, 5, set())
    environment = TaskAssignmentEnvironment(
        warehouse, {"a": (0, 0), "b": (1, 0)}, arrival_rate=0,
        arrival_horizon=1, candidate_count=2, stall_threshold=2,
        rolling_planner="ecbs", rolling_window=2,
        true_state_at=lambda _position: "BLOCKED",
    )
    tasks = [PickupDeliveryTask("a-task", (0, 2), (0, 4), 1),
             PickupDeliveryTask("b-task", (1, 2), (1, 4), 1)]
    environment._generator.generate = lambda tick: tasks if tick == 1 else []
    environment.step(WaitAction())
    environment.step(AssignAction("a"))
    environment.step(AssignAction("b"))
    result = environment.step(WaitAction())
    assert result.info["stall_events"] == 1
    assert result.info["stalled_robot_count"] == 2
    assert result.info["blocked_move_attempts"] == 2
    assert not result.info["planning_failed"]
    assert result.info["committed_vertex_collisions"] == 0
    assert result.info["committed_edge_swap_collisions"] == 0
    assert result.reward == -2 and not result.done
    assert not hasattr(result.observation, "stall_events")
    assert not environment.step(WaitAction()).info["stall_event"]
    environment.reset()
    assert environment.step(WaitAction()).info["stall_events"] == 0


def test_prevented_edge_swap_is_distinct_from_committed_collisions():
    environment = TaskAssignmentEnvironment(
        Warehouse(1, 3, set()), {"a": (0, 0), "b": (0, 1)},
        arrival_rate=0, arrival_horizon=1, candidate_count=1,
    )
    _, metrics = environment._resolve_execution({"a": (0, 1), "b": (0, 0)})
    assert metrics["execution_conflicts"] == 1
    assert metrics["committed_vertex_collisions"] == 0
    assert metrics["committed_edge_swap_collisions"] == 0
