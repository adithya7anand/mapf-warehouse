import pytest

from mapf_warehouse.probabilistic.baselines import (
    HMMRiskPredictor,
    LastObservationRiskPredictor,
    observation_only_risk,
    static_risk,
    stationary_distribution,
    stationary_risk,
)
from mapf_warehouse.probabilistic.hmm import HMMModel, default_hmm_model


def test_static_risk_uses_initial_non_free_probability():
    assert static_risk() == pytest.approx(0.30)


def test_observation_only_risk_returns_probability():
    for observation in ("CLEAR", "BUSY", "STUCK", None):
        risk = observation_only_risk(observation)
        assert 0.0 <= risk <= 1.0


def test_stuck_observation_has_higher_risk_than_clear():
    assert observation_only_risk("STUCK") > observation_only_risk("CLEAR")


def test_missing_observation_uses_static_baseline():
    assert observation_only_risk(None) == pytest.approx(static_risk())


def test_hmm_predictor_returns_valid_risk():
    predictor = HMMRiskPredictor()
    for observation in ("CLEAR", "BUSY", None, "STUCK"):
        risk = predictor.update(observation)
        assert 0.0 <= risk <= 1.0


def test_hmm_predictor_reset_restores_initial_belief():
    model = default_hmm_model()
    predictor = HMMRiskPredictor(model)
    predictor.update("STUCK")
    predictor.reset()
    assert predictor.filter.probabilities() == pytest.approx(
        dict(zip(model.hidden_states, model.initial))
    )


def test_stationary_distribution_is_invariant_under_transition():
    model = default_hmm_model()
    stationary = stationary_distribution(model)
    next_distribution = {
        state: sum(
            stationary[model.hidden_states[i]] * model.transition[i][j]
            for i in range(len(model.hidden_states))
        )
        for j, state in enumerate(model.hidden_states)
    }

    assert sum(stationary.values()) == pytest.approx(1.0)
    assert next_distribution == pytest.approx(stationary, abs=2e-12)
    assert stationary_risk(model) == pytest.approx(
        stationary["CONGESTED"] + stationary["BLOCKED"]
    )


def test_stationary_distribution_converges_for_periodic_chain():
    model = HMMModel(
        initial=(1.0, 0.0, 0.0),
        transition=(
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
    )

    assert stationary_distribution(model) == pytest.approx(
        {"FREE": 0.5, "CONGESTED": 0.5, "BLOCKED": 0.0}
    )


def test_last_observation_baseline_carries_forward_missing_reports():
    predictor = LastObservationRiskPredictor()

    initial_fallback = predictor.update(None)
    stuck_risk = predictor.update("STUCK")
    missing_risk = predictor.update(None)
    busy_risk = predictor.update("BUSY")
    missing_after_busy = predictor.update(None)

    assert initial_fallback == pytest.approx(static_risk())
    assert stuck_risk > initial_fallback
    assert missing_risk == pytest.approx(stuck_risk)
    assert missing_after_busy == pytest.approx(busy_risk)
    assert predictor.last_observation == "BUSY"

    predictor.reset()
    assert predictor.last_observation is None
    assert predictor.update(None) == pytest.approx(initial_fallback)
