import pytest

from mapf_warehouse.algorithms.astar import astar, manhattan_distance
from mapf_warehouse.models import Warehouse


def test_manhattan_distance():
    assert manhattan_distance((0, 0), (3, 4)) == 7


def test_astar_finds_shortest_path():
    warehouse = Warehouse(rows=5, cols=5, obstacles=set())

    path = astar(warehouse, (0, 0), (4, 4))

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (4, 4)
    assert len(path) - 1 == 8


def test_astar_avoids_obstacles():
    warehouse = Warehouse(
        rows=5,
        cols=5,
        obstacles={(0, 1), (1, 1), (2, 1)},
    )

    path = astar(warehouse, (0, 0), (0, 2))

    assert path is not None
    assert all(warehouse.is_valid(position) for position in path)
    assert len(path) - 1 == 8


def test_astar_returns_none_when_no_path_exists():
    warehouse = Warehouse(
        rows=3,
        cols=3,
        obstacles={(0, 1), (1, 0), (1, 2), (2, 1)},
    )

    assert astar(warehouse, (0, 0), (2, 2)) is None


def test_astar_rejects_invalid_start():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    with pytest.raises(ValueError, match="start"):
        astar(warehouse, (-1, 0), (2, 2))


def test_astar_start_equals_goal():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    assert astar(warehouse, (1, 1), (1, 1)) == [(1, 1)]
