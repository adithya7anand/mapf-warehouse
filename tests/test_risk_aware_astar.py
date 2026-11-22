from itertools import pairwise

import pytest

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.risk_aware_astar import risk_aware_astar
from mapf_warehouse.models.warehouse import Warehouse


def test_zero_risk_matches_shortest_path_length():
    warehouse = Warehouse(rows=5, cols=5, obstacles={(1, 1), (2, 1)})
    start = (0, 0)
    goal = (4, 4)

    baseline = astar(warehouse, start, goal)
    risk_path = risk_aware_astar(
        warehouse, start, goal, risk_at=lambda position: 0.0
    )

    assert baseline is not None
    assert risk_path is not None
    assert len(risk_path) == len(baseline)


def test_risk_aware_path_avoids_high_risk_cell():
    warehouse = Warehouse(rows=3, cols=5, obstacles=set())
    risky_cell = (1, 2)

    path = risk_aware_astar(
        warehouse,
        (1, 0),
        (1, 4),
        risk_at=lambda position: 1.0 if position == risky_cell else 0.0,
        risk_weight=5.0,
    )

    assert path is not None
    assert risky_cell not in path


def test_path_contains_only_valid_orthogonal_moves():
    warehouse = Warehouse(rows=4, cols=4, obstacles={(1, 1)})
    path = risk_aware_astar(
        warehouse, (0, 0), (3, 3), risk_at=lambda position: 0.2
    )

    assert path is not None
    assert all(warehouse.is_valid(position) for position in path)
    assert all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        for a, b in pairwise(path)
    )


def test_invalid_risk_weight_is_rejected():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())

    with pytest.raises(ValueError, match="risk_weight"):
        risk_aware_astar(
            warehouse, (0, 0), (1, 1),
            risk_at=lambda position: 0.0,
            risk_weight=-1.0,
        )


def test_out_of_range_risk_is_rejected():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())

    with pytest.raises(ValueError, match="Risk values"):
        risk_aware_astar(
            warehouse, (0, 0), (1, 1),
            risk_at=lambda position: 1.5,
        )

