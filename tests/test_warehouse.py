import pytest

from mapf_warehouse.models.warehouse import Warehouse


def test_valid_position():
    warehouse = Warehouse(rows=3, cols=4, obstacles=set())

    assert warehouse.is_valid((0, 0))
    assert warehouse.is_valid((2, 3))


def test_obstacle_is_invalid():
    warehouse = Warehouse(rows=3, cols=3, obstacles={(1, 1)})

    assert not warehouse.is_valid((1, 1))


def test_out_of_bounds_position_is_invalid():
    warehouse = Warehouse(rows=3, cols=3, obstacles=set())

    assert not warehouse.is_valid((-1, 0))
    assert not warehouse.is_valid((3, 0))


def test_neighbors_avoid_obstacles_and_boundaries():
    warehouse = Warehouse(rows=3, cols=3, obstacles={(0, 1)})

    neighbors = warehouse.get_neighbors((0, 0))

    assert set(neighbors) == {(1, 0)}


def test_invalid_dimensions_are_rejected():
    with pytest.raises(ValueError):
        Warehouse(rows=0, cols=3, obstacles=set())


def test_obstacle_outside_grid_is_rejected():
    with pytest.raises(ValueError):
        Warehouse(rows=3, cols=3, obstacles={(3, 0)})
