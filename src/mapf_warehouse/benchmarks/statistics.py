"""Small statistical helpers shared by benchmark scripts and tests."""

from __future__ import annotations

import math


def wilson_interval(
    successes: int, trials: int, confidence_z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    if trials == 0:
        return 0.0, 1.0
    z = confidence_z
    p_hat = successes / trials
    denom = 1 + z * z / trials
    center = (p_hat + z * z / (2 * trials)) / denom
    margin = z * math.sqrt(
        p_hat * (1 - p_hat) / trials + z * z / (4 * trials * trials)
    ) / denom
    return max(0.0, center - margin), min(1.0, center + margin)
