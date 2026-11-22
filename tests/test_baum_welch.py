from itertools import pairwise

import pytest

from mapf_warehouse.probabilistic.baum_welch import fit_baum_welch


def assert_distribution(values):
    assert all(value >= 0.0 for value in values)
    assert sum(values) == pytest.approx(1.0)


def test_training_returns_valid_transition_and_emission_rows():
    sequences = [
        ("CLEAR", "CLEAR", "BUSY", "BUSY", "STUCK"),
        ("CLEAR", None, "BUSY", "STUCK", "STUCK"),
        ("BUSY", "BUSY", None, "STUCK"),
    ]

    result = fit_baum_welch(sequences, max_iterations=20)
    model = result.model

    assert_distribution(model.initial)
    for row in model.transition:
        assert_distribution(row)
    for row in model.emission:
        assert_distribution(row)
    assert result.iterations >= 1
    assert result.log_likelihood_history


def test_missing_observations_are_supported():
    result = fit_baum_welch(
        [("CLEAR", None, "BUSY", None, "STUCK")],
        max_iterations=10,
    )
    assert all(
        value >= 0.0
        for row in result.model.emission
        for value in row
    )


def test_training_accepts_multiple_sequences():
    result = fit_baum_welch(
        [("CLEAR", "BUSY"), ("STUCK", "STUCK"), ("CLEAR", None)],
        max_iterations=5,
    )
    assert len(result.model.transition) == 3
    assert len(result.model.emission) == 3


def test_unknown_observation_is_rejected():
    with pytest.raises(ValueError, match="Unknown observation"):
        fit_baum_welch([("CLEAR", "UNKNOWN")])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": 0},
        {"tolerance": -1.0},
        {"pseudocount": 0.0},
    ],
)
def test_invalid_training_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        fit_baum_welch([("CLEAR", "BUSY")], **kwargs)


def test_empty_sequences_are_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        fit_baum_welch([()])


def test_log_likelihood_improves_and_converges_with_missing_reports():
    sequences = [
        ("CLEAR", "CLEAR", "BUSY", "BUSY", "STUCK"),
        ("CLEAR", None, "BUSY", "STUCK", "STUCK"),
        ("BUSY", "BUSY", None, "STUCK"),
    ]

    tolerance = 1e-6
    result = fit_baum_welch(
        sequences,
        max_iterations=100,
        tolerance=tolerance,
    )

    history = result.log_likelihood_history

    assert result.converged
    assert len(history) >= 2
    assert all(
        later >= earlier - 1e-9
        for earlier, later in pairwise(history)
    )
    assert history[-1] - history[-2] <= tolerance


def test_baum_welch_learns_initial_distribution():
    from mapf_warehouse.probabilistic.hmm import HMMModel

    sequences = (
        [("CLEAR", "CLEAR", "CLEAR")] * 40
        + [("STUCK", "STUCK", "STUCK")] * 40
    )

    starting_model = HMMModel(
        initial=(0.70, 0.20, 0.10),
    )

    result = fit_baum_welch(
        sequences,
        initial_model=starting_model,
        max_iterations=50,
    )

    assert_distribution(result.model.initial)
    assert result.model.initial != starting_model.initial

