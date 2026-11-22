"""Tests for synthetic congestion observation generation."""

import pytest

from mapf_warehouse.simulation.congestion_generator import CongestionGenerator


def test_observations_are_from_model_vocabulary():
    generator = CongestionGenerator(seed=7)

    observations = {
        generator.observe((0, 0))
        for _ in range(100)
    }

    assert observations <= {"CLEAR", "BUSY", "STUCK", None}
    assert observations - {None}


def test_same_seed_produces_same_observations():
    first = CongestionGenerator(seed=42)
    second = CongestionGenerator(seed=42)

    positions = [(0, 0), (0, 1), (1, 0), (0, 0), (0, 1)]

    assert [first.observe(p) for p in positions] == [
        second.observe(p) for p in positions
    ]


def test_different_cells_have_independent_hidden_states():
    generator = CongestionGenerator(seed=12)

    generator.observe((0, 0))
    generator.observe((1, 1))

    assert set(generator._states) == {(0, 0), (1, 1)}


def test_missing_probability_one_always_returns_none():
    generator = CongestionGenerator(seed=3, missing_probability=1.0)

    assert all(generator.observe((0, 0)) is None for _ in range(20))


def test_missing_probability_zero_returns_observations():
    generator = CongestionGenerator(seed=3, missing_probability=0.0)

    assert all(
        generator.observe((0, 0)) in {"CLEAR", "BUSY", "STUCK"}
        for _ in range(20)
    )


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_invalid_missing_probability_is_rejected(probability):
    with pytest.raises(ValueError, match="missing_probability"):
        CongestionGenerator(missing_probability=probability)


def test_reset_clears_tracked_hidden_states():
    generator = CongestionGenerator(seed=10)
    generator.observe((0, 0))
    generator.observe((1, 0))

    generator.reset()

    assert generator._states == {}

def test_hidden_state_at_returns_model_state_without_advancing():
    generator = CongestionGenerator(seed=21)
    generator.observe((0, 0))

    state_before = generator.hidden_state_at((0, 0))
    state_again = generator.hidden_state_at((0, 0))

    assert state_before in {"FREE", "CONGESTED", "BLOCKED"}
    assert state_again == state_before


def test_hidden_state_at_rejects_uninitialized_position():
    generator = CongestionGenerator(seed=21)

    with pytest.raises(KeyError, match="No hidden state"):
        generator.hidden_state_at((0, 0))
