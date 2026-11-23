"""Paired, independent-unit inference without SciPy."""

from collections.abc import Mapping
from math import comb

import numpy as np


def paired_summary(
    reference: Mapping[object, float], treatment: Mapping[object, float], *,
    seed: int = 5100, resamples: int = 10000, confidence: float = 0.95,
) -> dict:
    """Treatment minus reference; require identical, finite independent units.

    Keys are seed/scenario units, never ticks. Average nested training-seed
    repeats within each evaluation seed before passing them here. Missing or
    timed-out outcomes must be disclosed, not silently dropped by this helper.
    """
    if not reference or reference.keys() != treatment.keys():
        raise ValueError("paired samples need identical nonempty keys")
    if (not 0 < confidence < 1 or isinstance(resamples, bool)
            or not isinstance(resamples, int) or resamples < 1):
        raise ValueError("invalid confidence or resample count")
    keys = sorted(reference, key=repr)
    a = np.asarray([reference[key] for key in keys], dtype=float)
    b = np.asarray([treatment[key] for key in keys], dtype=float)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("paired values must be finite")
    differences = b - a
    n = len(differences)
    positive, negative = int(sum(differences > 0)), int(sum(differences < 0))
    non_ties = positive + negative
    # Exact two-sided binomial sign test; exact ties are excluded.
    probability = min(1.0, 2 * sum(comb(non_ties, k)
                                  for k in range(min(positive, negative) + 1)) / 2**non_ties)
    interval = None
    if n >= 2:
        rng = np.random.default_rng(seed)
        samples = np.empty(resamples)
        # Bound memory even for a large seed count / resample request.
        for start in range(0, resamples, 1000):
            count = min(1000, resamples - start)
            samples[start:start + count] = differences[rng.integers(0, n, (count, n))].mean(1)
        tail = (1 - confidence) / 2
        interval = np.quantile(samples, [tail, 1 - tail]).tolist()
    return {
        "n_pairs": n, "mean_difference": float(differences.mean()),
        "confidence": confidence, "bootstrap_interval": interval,
        "bootstrap_seed": seed, "resamples": resamples,
        "positive": positive, "negative": negative, "ties": n - non_ties,
        "sign_test_p": probability,
    }
