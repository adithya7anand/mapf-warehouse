"""Tests for the per-cell probabilistic risk map."""

import pytest

from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models.warehouse import Warehouse


@pytest.fixture
def warehouse():
    return Warehouse(rows=3, cols=3, obstacles={(1, 1)})


@pytest.fixture
def risk_map(warehouse):
    return RiskMap(warehouse)


def test_initial_risk_uses_hmm_initial_belief(risk_map):
    assert risk_map.risk((0, 0)) == pytest.approx(0.30)


def test_busy_observation_updates_cell(risk_map):
    initial_risk = risk_map.risk((0, 0))

    risk_map.update((0, 0), "BUSY")

    assert risk_map.risk((0, 0)) != pytest.approx(initial_risk)


def test_stuck_observation_increases_risk(risk_map):
    initial_risk = risk_map.risk((0, 0))

    risk_map.update((0, 0), "STUCK")

    assert risk_map.risk((0, 0)) > initial_risk


def test_missing_observation_performs_prediction(risk_map):
    before = risk_map.probabilities_at((0, 0))

    risk_map.update((0, 0), None)

    after = risk_map.probabilities_at((0, 0))
    assert sum(after.values()) == pytest.approx(1.0)
    assert after != before


def test_cells_have_independent_beliefs(risk_map):
    risk_map.update((0, 0), "STUCK")

    assert risk_map.probabilities_at((0, 1)) == {
        "FREE": 0.70,
        "CONGESTED": 0.20,
        "BLOCKED": 0.10,
    }


def test_invalid_observation_is_rejected(risk_map):
    with pytest.raises(ValueError, match="Unknown observation"):
        risk_map.update((0, 0), "UNKNOWN")


def test_obstacle_cell_is_rejected(risk_map):
    with pytest.raises(ValueError, match="Invalid warehouse position"):
        risk_map.risk((1, 1))


def test_out_of_bounds_cell_is_rejected(risk_map):
    with pytest.raises(ValueError, match="Invalid warehouse position"):
        risk_map.update((3, 0), "CLEAR")


def test_snapshot_contains_tracked_cells(risk_map):
    risk_map.update((0, 0), "BUSY")
    risk_map.update((2, 2), "CLEAR")

    result = risk_map.snapshot()

    assert set(result) == {(0, 0), (2, 2)}
    assert all(0.0 <= value <= 1.0 for value in result.values())


def test_reset_one_cell(risk_map):
    risk_map.update((0, 0), "STUCK")
    risk_map.reset((0, 0))

    assert risk_map.probabilities_at((0, 0)) == {
        "FREE": 0.70,
        "CONGESTED": 0.20,
        "BLOCKED": 0.10,
    }


def test_reset_all_cells(risk_map):
    risk_map.update((0, 0), "STUCK")
    risk_map.update((0, 1), "BUSY")

    risk_map.reset()

    assert risk_map.snapshot() == {}



def test_cells_in_same_segment_share_belief_and_risk():
    warehouse = Warehouse(rows=2, cols=3, obstacles=set())
    risk_map = RiskMap(
        warehouse,
        cell_to_segment={(0, 0): "aisle-A", (0, 1): "aisle-A", (1, 0): "aisle-B"},
    )

    risk_map.update((0, 0), "STUCK")

    assert risk_map.probabilities_at((0, 1)) == risk_map.probabilities_at((0, 0))
    assert risk_map.risk((0, 1)) == pytest.approx(risk_map.risk((0, 0)))
    assert risk_map.probabilities_at((1, 0)) == {
        "FREE": 0.70,
        "CONGESTED": 0.20,
        "BLOCKED": 0.10,
    }


def test_segment_update_snapshot_projects_to_all_segment_cells():
    warehouse = Warehouse(rows=2, cols=2, obstacles=set())
    risk_map = RiskMap(
        warehouse,
        cell_to_segment={(0, 0): "aisle-A", (0, 1): "aisle-A"},
    )

    risk_map.update((0, 0), "BUSY")

    snapshot = risk_map.snapshot()
    assert set(snapshot) == {(0, 0), (0, 1)}
    assert snapshot[(0, 0)] == pytest.approx(snapshot[(0, 1)])


def test_reset_cell_resets_its_entire_segment():
    warehouse = Warehouse(rows=1, cols=2, obstacles=set())
    risk_map = RiskMap(
        warehouse,
        cell_to_segment={(0, 0): "aisle-A", (0, 1): "aisle-A"},
    )
    risk_map.update((0, 0), "STUCK")

    risk_map.reset((0, 1))

    assert risk_map.probabilities_at((0, 0)) == {
        "FREE": 0.70,
        "CONGESTED": 0.20,
        "BLOCKED": 0.10,
    }
    assert risk_map.snapshot() == {}
