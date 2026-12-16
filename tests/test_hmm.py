import pytest

from mapf_warehouse.probabilistic import HMMFilter, HMMModel, default_hmm_model
from mapf_warehouse.probabilistic.baum_welch import _forward_backward
from mapf_warehouse.probabilistic.hmm import canonicalize_states


def assert_distribution(values):
    assert all(v >= 0 for v in values)
    assert sum(values) == pytest.approx(1.0)

def test_default_model_probabilities_are_valid():
    model = default_hmm_model()
    assert_distribution(model.initial)
    for row in model.transition + model.emission:
        assert_distribution(row)

def test_filter_starts_with_initial_distribution():
    model = default_hmm_model()
    assert HMMFilter(model).belief == model.initial

def test_clear_report_updates_belief():
    result = HMMFilter(default_hmm_model()).update("CLEAR")
    assert_distribution(result)
    assert result[0] > result[2]

def test_stuck_report_increases_blocked_probability():
    model = default_hmm_model()
    predicted = HMMFilter(model).predict()
    updated = HMMFilter(model).update("STUCK")
    assert updated[2] > predicted[2]
    assert_distribution(updated)

def test_missing_report_only_performs_prediction():
    model = default_hmm_model()
    missing = HMMFilter(model).update(None)
    prediction = HMMFilter(model).predict()
    assert missing == pytest.approx(prediction)
    assert_distribution(missing)

def test_sequence_with_missing_reports_stays_valid():
    estimator = HMMFilter(default_hmm_model())
    for report in ("CLEAR", None, "BUSY", None, "STUCK", "BUSY"):
        assert_distribution(estimator.update(report))

def test_unknown_observation_is_rejected():
    estimator = HMMFilter(default_hmm_model())
    previous = estimator.belief
    with pytest.raises(ValueError, match="Unknown observation"):
        estimator.update("UNKNOWN")
    assert estimator.belief == previous


def test_impossible_observation_does_not_advance_belief():
    estimator = HMMFilter(HMMModel(emission=((1, 0, 0),) * 3))
    previous = estimator.belief
    with pytest.raises(ValueError, match="positive total"):
        estimator.update("STUCK")
    assert estimator.belief == previous


@pytest.mark.parametrize("belief", [(float("nan"), 1, 0), (float("inf"), 1, 0),
                                    (1e308, 1e308, 0)])
def test_nonfinite_belief_or_normalizer_is_rejected(belief):
    with pytest.raises(ValueError, match="finite"):
        HMMFilter(default_hmm_model(), belief)

def test_invalid_probability_row_is_rejected():
    with pytest.raises(ValueError, match="sum to 1.0"):
        HMMModel(transition=((0.8, 0.1, 0.1), (0.2, 0.2, 0.2), (0.1, 0.2, 0.7)))

def test_risk_map_has_congestion_and_blockage():
    risk = HMMFilter(default_hmm_model()).risk_map()
    assert set(risk) == {"P(congested)", "P(blocked)"}
    assert all(0 <= value <= 1 for value in risk.values())


def test_canonicalize_states_reorders_model_correctly():
    # Deliberately shuffled: BLOCKED, FREE, CONGESTED
    model = HMMModel(
        hidden_states=("BLOCKED", "FREE", "CONGESTED"),
        initial=(0.10, 0.70, 0.20),
        transition=(
            (0.65, 0.10, 0.25),
            (0.03, 0.80, 0.17),
            (0.15, 0.20, 0.65),
        ),
        emission=(
            (0.05, 0.15, 0.80),
            (0.85, 0.12, 0.03),
            (0.15, 0.70, 0.15),
        ),
    )

    canonical = canonicalize_states(model)

    assert canonical.hidden_states == ("FREE", "CONGESTED", "BLOCKED")
    assert canonical.initial == pytest.approx((0.70, 0.20, 0.10))

    assert canonical.emission[0] == pytest.approx((0.85, 0.12, 0.03))
    assert canonical.emission[1] == pytest.approx((0.15, 0.70, 0.15))
    assert canonical.emission[2] == pytest.approx((0.05, 0.15, 0.80))

    expected_transition = (
        (0.80, 0.17, 0.03),
        (0.20, 0.65, 0.15),
        (0.10, 0.25, 0.65),
    )
    for actual_row, expected_row in zip(canonical.transition, expected_transition):
        assert actual_row == pytest.approx(expected_row)


def test_canonicalize_states_rejects_ambiguous_identification():
    model = HMMModel(
        emission=(
            (0.60, 0.10, 0.30),
            (0.50, 0.30, 0.20),
            (0.40, 0.40, 0.20),
        ),
    )

    with pytest.raises(ValueError, match="cannot be identified"):
        canonicalize_states(model)

def test_canonicalization_preserves_sequence_likelihood():
    model = HMMModel(
        hidden_states=("BLOCKED", "FREE", "CONGESTED"),
        initial=(0.10, 0.70, 0.20),
        transition=(
            (0.65, 0.10, 0.25),
            (0.03, 0.80, 0.17),
            (0.15, 0.20, 0.65),
        ),
        emission=(
            (0.05, 0.15, 0.80),
            (0.85, 0.12, 0.03),
            (0.15, 0.70, 0.15),
        ),
    )

    sequence = ("CLEAR", "BUSY", "STUCK", "CLEAR", None, "BUSY")

    canonical = canonicalize_states(model)

    original_likelihood = _forward_backward(model, sequence)[2]
    canonical_likelihood = _forward_backward(canonical, sequence)[2]

    assert canonical_likelihood == pytest.approx(original_likelihood)
