"""Tests for the integrated congestion simulation environment."""

import pytest

from mapf_warehouse.models.warehouse import Warehouse
from mapf_warehouse.simulation.environment import SimulationEnvironment


@pytest.fixture
def warehouse():
    return Warehouse(rows=3, cols=3, obstacles={(1, 1)})


def test_step_returns_risk_for_each_traversable_cell(warehouse):
    environment = SimulationEnvironment(warehouse, seed=10)

    risks = environment.step()

    expected_cells = {
        (row, col)
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }
    assert set(risks) == expected_cells
    assert (1, 1) not in risks
    assert all(0.0 <= risk <= 1.0 for risk in risks.values())


def test_step_records_observations_and_increments_counter(warehouse):
    environment = SimulationEnvironment(warehouse, seed=11)

    environment.step()

    assert environment.step_number == 1
    assert len(environment.last_observations) == 8
    assert set(environment.last_observations.values()) <= {
        "CLEAR", "BUSY", "STUCK", None
    }


def test_multiple_steps_update_risk_estimates(warehouse):
    environment = SimulationEnvironment(warehouse, seed=12)

    first = environment.step()
    second = environment.step()

    assert environment.step_number == 2
    assert set(first) == set(second)


def test_missing_observations_are_supported(warehouse):
    environment = SimulationEnvironment(
        warehouse,
        seed=13,
        missing_probability=1.0,
    )

    risks = environment.step()

    assert all(value is None for value in environment.last_observations.values())
    assert len(risks) == 8


def test_same_seed_produces_same_simulation(warehouse):
    first = SimulationEnvironment(warehouse, seed=42)
    second = SimulationEnvironment(warehouse, seed=42)

    for _ in range(3):
        assert first.step() == second.step()
        assert first.last_observations == second.last_observations


def test_reset_clears_risk_and_step_state(warehouse):
    environment = SimulationEnvironment(warehouse, seed=14)
    environment.step()

    environment.reset()

    assert environment.step_number == 0
    assert environment.last_observations == {}
    assert environment.risk_map.snapshot() == {}


def test_invalid_missing_probability_is_rejected(warehouse):
    with pytest.raises(ValueError, match="missing_probability"):
        SimulationEnvironment(warehouse, missing_probability=1.5)

def test_step_records_ground_truth_for_each_traversable_cell(warehouse):
    environment = SimulationEnvironment(warehouse, seed=22)

    environment.step()

    assert len(environment.last_hidden_states) == 8
    assert set(environment.last_hidden_states) == set(
        environment.last_observations
    )
    assert set(environment.last_hidden_states.values()) <= {
        "FREE", "CONGESTED", "BLOCKED"
    }


def test_reset_clears_ground_truth(warehouse):
    environment = SimulationEnvironment(warehouse, seed=23)
    environment.step()

    environment.reset()

    assert environment.last_hidden_states == {}


def test_cells_in_same_segment_share_hidden_state(warehouse):
    cell_to_segment = {
        (0, 0): "aisle_a",
        (0, 1): "aisle_a",
        (0, 2): "aisle_a",
    }
    environment = SimulationEnvironment(
        warehouse,
        seed=31,
        cell_to_segment=cell_to_segment,
    )

    environment.step()

    segment_states = {
        environment.last_hidden_states[position]
        for position in cell_to_segment
    }

    assert len(segment_states) == 1


def test_segment_filter_updates_once_per_step(warehouse):
    cell_to_segment = {
        (0, 0): "aisle_a",
        (0, 1): "aisle_a",
        (0, 2): "aisle_a",
    }
    environment = SimulationEnvironment(
        warehouse,
        seed=32,
        cell_to_segment=cell_to_segment,
    )

    environment.step()

    # All three cells share one segment filter.
    assert len(environment.risk_map._filters) == 6


def test_missing_observation_is_shared_within_segment(warehouse):
    cell_to_segment = {
        (0, 0): "aisle_a",
        (0, 1): "aisle_a",
        (0, 2): "aisle_a",
    }
    environment = SimulationEnvironment(
        warehouse,
        seed=33,
        missing_probability=1.0,
        cell_to_segment=cell_to_segment,
    )

    environment.step()

    assert all(
        environment.last_observations[position] is None
        for position in cell_to_segment
    )
    assert len({
        environment.last_hidden_states[position]
        for position in cell_to_segment
    }) == 1



def test_sparse_sensing_only_reports_nearby_segments(warehouse):
    cell_to_segment = {(0, 0): "aisle", (0, 1): "aisle", (0, 2): "aisle"}
    environment = SimulationEnvironment(
        warehouse, seed=71, cell_to_segment=cell_to_segment
    )

    environment.step({"r1": (0, 1)})

    assert environment.last_reporters["aisle"] == "r1"
    assert environment.last_observations[(0, 0)] in {"CLEAR", "BUSY", "STUCK"}
    assert environment.last_observations[(2, 2)] is None
    assert len(environment.risk_map._filters) == 6


def test_sparse_sensing_uses_nearest_robot_then_robot_id(warehouse):
    segment = {(0, 0): "aisle", (0, 1): "aisle", (0, 2): "aisle"}
    environment = SimulationEnvironment(warehouse, seed=72, cell_to_segment=segment)

    environment.step({"z_robot": (1, 1), "b_robot": (0, 1), "a_robot": (0, 1)})

    assert environment.last_reporters["aisle"] == "a_robot"


def test_sparse_sensing_without_eligible_robot_is_prediction_only(warehouse):
    environment = SimulationEnvironment(warehouse, seed=73)

    environment.step({})

    assert all(value is None for value in environment.last_observations.values())
    assert all(reporter is None for reporter in environment.last_reporters.values())


def test_reset_replays_hidden_states_and_sparse_reports(warehouse):
    environment = SimulationEnvironment(warehouse, seed=74)
    robots = {"r1": (0, 0)}
    first_risk = environment.step(robots)
    first_observations = environment.last_observations.copy()
    first_states = environment.last_hidden_states.copy()

    environment.reset()

    assert environment.step(robots) == first_risk
    assert environment.last_observations == first_observations
    assert environment.last_hidden_states == first_states
