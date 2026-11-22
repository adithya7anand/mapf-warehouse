import math

import pytest

from mapf_warehouse.probabilistic.metrics import multiclass_log_loss


def test_multiclass_log_loss_scores_observed_class_probability():
    probabilities = {"FREE": 0.7, "CONGESTED": 0.2, "BLOCKED": 0.1}

    assert multiclass_log_loss(probabilities, "CONGESTED") == pytest.approx(
        -math.log(0.2)
    )


def test_multiclass_log_loss_floors_zero_probability():
    probabilities = {"FREE": 1.0, "CONGESTED": 0.0, "BLOCKED": 0.0}

    assert multiclass_log_loss(
        probabilities, "BLOCKED", epsilon=1e-12
    ) == pytest.approx(-math.log(1e-12))


@pytest.mark.parametrize(
    ("probabilities", "actual_state", "epsilon", "message"),
    [
        ({"FREE": 0.8, "BLOCKED": 0.3}, "FREE", 1e-15, "sum to 1"),
        ({"FREE": 1.0}, "UNKNOWN", 1e-15, "Unknown actual state"),
        ({"FREE": 1.0}, "FREE", 0.0, "epsilon"),
        ({"FREE": float("nan")}, "FREE", 1e-15, "Probabilities"),
    ],
)
def test_multiclass_log_loss_rejects_invalid_inputs(
    probabilities, actual_state, epsilon, message
):
    with pytest.raises(ValueError, match=message):
        multiclass_log_loss(
            probabilities,
            actual_state,
            epsilon=epsilon,
        )
