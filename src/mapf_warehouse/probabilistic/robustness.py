"""Helpers for controlled HMM observation-noise experiments."""

from dataclasses import replace

from mapf_warehouse.probabilistic.hmm import HMMModel


def with_emission_noise(model: HMMModel, noise_level: float) -> HMMModel:
    """Blend emission rows toward a uniform observation distribution.

    A level of zero preserves the model. A level of one makes reports
    independent of the hidden state while preserving valid stochastic rows.
    """
    if not 0.0 <= noise_level <= 1.0:
        raise ValueError("noise_level must be between 0 and 1")

    observation_count = len(model.observations)
    uniform = 1.0 / observation_count
    emission = tuple(
        tuple(
            (1.0 - noise_level) * probability + noise_level * uniform
            for probability in row
        )
        for row in model.emission
    )
    return replace(model, emission=emission)
