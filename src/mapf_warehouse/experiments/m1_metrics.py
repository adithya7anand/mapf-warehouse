"""First-observation-correct filters and calibration on identical offline logs."""

import numpy as np

from mapf_warehouse.probabilistic.baselines import stationary_distribution
from mapf_warehouse.probabilistic.hmm import HMMModel

ESTIMATORS = ("known_hmm", "learned_hmm", "last_observation", "stationary")


def predictions(observed: np.ndarray, model: HMMModel, method: str):
    """Yield (segments, 3) probabilities; -1 represents a missing report.

    Time zero uses pi directly, matching Baum–Welch and the simulator's first
    draw. Later HMM updates predict through A then condition on the report.
    Last-observation keeps pi*B[:,last_report], with pi before its first report.
    """
    initial, transition, emission = map(np.asarray, (model.initial, model.transition, model.emission))
    belief = np.tile(initial, (observed.shape[1], 1))
    stationary = np.asarray(list(stationary_distribution(model).values()))
    for tick, reports in enumerate(observed):
        available = reports >= 0
        if method == "stationary":
            yield np.broadcast_to(stationary, belief.shape)
            continue
        if method in ("known_hmm", "learned_hmm"):
            if tick:
                belief = belief @ transition
        elif method == "last_observation":
            belief[available] = initial
        else:
            raise ValueError(f"unknown estimator {method}")
        belief[available] *= emission[:, reports[available]].T
        belief /= belief.sum(1, keepdims=True)
        yield belief.copy()


def score_predictions(states: np.ndarray, probabilities, *, bins: int = 10):
    counts = np.zeros((2, bins), dtype=np.int64)
    predicted_sum, actual_sum = np.zeros((2, bins)), np.zeros((2, bins))
    total = correct = 0
    nll = brier = 0.0
    for actual, probability in zip(states, probabilities, strict=True):
        if probability.shape != (len(actual), 3) or not np.all(np.isfinite(probability)):
            raise ValueError("invalid prediction shape or nonfinite probability")
        if np.any(probability < 0) or not np.allclose(probability.sum(1), 1):
            raise ValueError("probabilities must be normalized and nonnegative")
        labels = probability.argmax(1)
        wins = labels == actual
        correct += int(wins.sum())
        nll -= float(np.log(np.maximum(probability[np.arange(len(actual)), actual], 1e-15)).sum())
        truth = np.eye(3)[actual]
        brier += float(((probability - truth)**2).sum())
        total += len(actual)
        for kind, (predicted, outcomes) in enumerate(((probability.max(1), wins),
                                                       (1 - probability[:, 0], actual != 0))):
            indices = np.minimum((predicted * bins).astype(int), bins - 1)
            counts[kind] += np.bincount(indices, minlength=bins)
            predicted_sum[kind] += np.bincount(indices, weights=predicted, minlength=bins)
            actual_sum[kind] += np.bincount(indices, weights=outcomes, minlength=bins)
    if not total:
        raise ValueError("cannot score empty predictions")
    calibration = [{"kind": label, "bin": b, "lower": b / bins, "upper": (b + 1) / bins,
                    "count": int(counts[k, b]), "predicted_sum": float(predicted_sum[k, b]),
                    "actual_sum": float(actual_sum[k, b])}
                   for k, label in enumerate(("top_label", "nonfree_risk")) for b in range(bins)]
    return {
        "samples": total, "accuracy": correct / total, "log_loss": nll / total,
        "brier": brier / total,
        "ece": float(np.abs(predicted_sum[0] - actual_sum[0]).sum()) / total,
        "risk_ece": float(np.abs(predicted_sum[1] - actual_sum[1]).sum()) / total,
        "calibration": calibration,
    }


def log_likelihood(observed: np.ndarray, model: HMMModel) -> float:
    """Observation-only scaled forward likelihood, independent of true labels."""
    belief = np.tile(model.initial, (observed.shape[1], 1))
    emission = np.asarray(model.emission)
    score = 0.0
    for tick, reports in enumerate(observed):
        if tick:
            belief = belief @ np.asarray(model.transition)
        available = reports >= 0
        belief[available] *= emission[:, reports[available]].T
        scale = belief.sum(1)
        if np.any(scale <= 0):
            return float("-inf")
        score += float(np.log(scale).sum())
        belief /= scale[:, None]
    return score
