import pytest

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.models import Position


def test_detects_vertex_conflict() -> None:
    paths: dict[str, list[Position]] = {
        "R1": [(0, 0), (0, 1), (0, 2)],
        "R2": [(1, 0), (0, 1), (1, 2)],
    }

    conflicts = detect_conflicts(paths)

    assert any(
        conflict.conflict_type == "vertex"
        and conflict.timestep == 1
        and conflict.position == (0, 1)
        for conflict in conflicts
    )


def test_detects_edge_swap_conflict() -> None:
    paths: dict[str, list[Position]] = {
        "R1": [(0, 0), (0, 1)],
        "R2": [(0, 1), (0, 0)],
    }

    conflicts = detect_conflicts(paths)

    assert any(
        conflict.conflict_type == "edge_swap" and conflict.timestep == 0
        for conflict in conflicts
    )


def test_no_conflict_for_separate_paths() -> None:
    paths: dict[str, list[Position]] = {
        "R1": [(0, 0), (0, 1)],
        "R2": [(1, 0), (1, 1)],
    }

    assert detect_conflicts(paths) == []


def test_finished_agent_stays_at_goal() -> None:
    paths: dict[str, list[Position]] = {
        "R1": [(0, 0), (0, 1)],
        "R2": [(1, 1), (1, 1), (0, 1)],
    }

    conflicts = detect_conflicts(paths)

    assert any(
        conflict.conflict_type == "vertex"
        and conflict.timestep == 2
        and conflict.position == (0, 1)
        for conflict in conflicts
    )


def test_rejects_empty_path() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        detect_conflicts({"R1": []})
