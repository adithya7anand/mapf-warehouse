from mapf_warehouse.benchmarks.aisle_segments import (
    derive_aisle_segments,
    validate_aisle_segments,
)
from mapf_warehouse.models import Warehouse


def test_plus_corridors_assign_tie_intersection_to_horizontal():
    passable = {
        (0, 2), (1, 2), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),
        (3, 2), (4, 2),
    }
    warehouse = Warehouse(
        rows=5,
        cols=5,
        obstacles={(r, c) for r in range(5) for c in range(5)} - passable,
    )

    mapping = derive_aisle_segments(warehouse)

    assert set(mapping) == passable
    assert mapping[(2, 2)].startswith("H-")
    assert len(set(mapping.values())) == 3
    assert len({mapping[(2, col)] for col in range(5) if (2, col) in passable}) == 1
    assert mapping[(0, 2)] == mapping[(1, 2)]
    assert mapping[(3, 2)] == mapping[(4, 2)]
    assert mapping[(0, 2)] != mapping[(3, 2)]
    validate_aisle_segments(warehouse, mapping)


def test_open_square_ties_resolve_into_horizontal_rows():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    mapping = derive_aisle_segments(warehouse)

    assert len(set(mapping.values())) == 3
    assert all(mapping[(row, 0)] == mapping[(row, 2)] for row in range(3))
    assert all(segment_id.startswith("H-") for segment_id in mapping.values())


def test_segment_ids_are_deterministic():
    warehouse = Warehouse(rows=4, cols=5, obstacles={(1, 1), (2, 3)})

    assert derive_aisle_segments(warehouse) == derive_aisle_segments(warehouse)


def test_validator_rejects_missing_and_obstacle_cells():
    warehouse = Warehouse(rows=2, cols=2, obstacles={(1, 1)})

    try:
        validate_aisle_segments(warehouse, {(0, 0): "H-r000-c000-000"})
    except ValueError as exc:
        assert "missing=2" in str(exc)
    else:
        raise AssertionError("incomplete mapping should be rejected")

    try:
        validate_aisle_segments(
            warehouse,
            {(0, 0): "H-r000-c000-001", (0, 1): "H-r000-c000-001",
             (1, 0): "H-r000-c000-001", (1, 1): "H-r000-c000-001"},
        )
    except ValueError as exc:
        assert "invalid=1" in str(exc)
    else:
        raise AssertionError("mapping an obstacle should be rejected")


def test_validator_rejects_disconnected_segment():
    warehouse = Warehouse(rows=1, cols=3, obstacles={(0, 1)})
    mapping = {(0, 0): "H-r000-c000-002", (0, 2): "H-r000-c000-002"}

    try:
        validate_aisle_segments(warehouse, mapping)
    except ValueError as exc:
        assert "disconnected" in str(exc)
    else:
        raise AssertionError("disconnected cells must not share a segment")

