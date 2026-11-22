"""Scoring metrics for probabilistic hidden-state predictions."""

from collections.abc import Mapping
from math import isfinite, log


def multiclass_log_loss(
    probabilities: Mapping[str, float],
    actual_state: str,
    *,
    epsilon: float = 1e-15,
) -> float:
    """Return categorical negative log-likelihood for one prediction.

    ``epsilon`` floors the probability assigned to the observed class so a
    zero-probability prediction has a finite, reproducible penalty.
    """
    if actual_state not in probabilities:
        raise ValueError(f"Unknown actual state: {actual_state!r}")
    if not isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be finite and between 0 and 1")

    values = tuple(float(value) for value in probabilities.values())
    if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("Probabilities must be finite and between 0 and 1")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError("Probabilities must sum to 1")

    observed_probability = float(probabilities[actual_state])
    return -log(max(observed_probability, epsilon))
