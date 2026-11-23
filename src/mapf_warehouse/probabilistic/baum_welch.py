"""Baum-Welch training for discrete hidden Markov models."""
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log

from .hmm import HMMModel

Observation = str | None
ObservationSequence = Sequence[Observation]


@dataclass(frozen=True)
class BaumWelchResult:
    """Learned model and training diagnostics."""

    model: HMMModel
    log_likelihood_history: tuple[float, ...]
    iterations: int
    converged: bool


def _emission_vector(model: HMMModel, observation: Observation) -> tuple[float, ...]:
    """Return emission likelihoods; missing observations are uninformative."""
    if observation is None:
        return (1.0,) * len(model.hidden_states)

    obs_index = model.observation_index(observation)
    return tuple(row[obs_index] for row in model.emission)


def _normalize(values: Sequence[float]) -> tuple[float, ...]:
    total = sum(values)
    if not isfinite(total) or total <= 0.0:
        raise ValueError("Cannot normalize a zero or invalid probability total")
    return tuple(value / total for value in values)


def _forward_backward(model: HMMModel, sequence: ObservationSequence):
    """Compute scaled forward/backward values, gamma, xi, and log likelihood."""
    n_states = len(model.hidden_states)
    length = len(sequence)

    if length == 0:
        raise ValueError("Observation sequences must not be empty")

    emissions = [_emission_vector(model, obs) for obs in sequence]
    alpha: list[tuple[float, ...]] = []
    scales: list[float] = []

    first = tuple(
        model.initial[i] * emissions[0][i] for i in range(n_states)
    )
    scale = sum(first)
    if scale <= 0.0 or not isfinite(scale):
        raise ValueError("Sequence has zero or invalid likelihood")
    alpha.append(tuple(value / scale for value in first))
    scales.append(scale)

    for t in range(1, length):
        current = tuple(
            emissions[t][j]
            * sum(alpha[t - 1][i] * model.transition[i][j]
                  for i in range(n_states))
            for j in range(n_states)
        )
        scale = sum(current)
        if scale <= 0.0 or not isfinite(scale):
            raise ValueError("Sequence has zero or invalid likelihood")
        alpha.append(tuple(value / scale for value in current))
        scales.append(scale)

    beta: list[tuple[float, ...]] = [(1.0,) * n_states for _ in sequence]
    for t in range(length - 2, -1, -1):
        values = tuple(
            sum(
                model.transition[i][j]
                * emissions[t + 1][j]
                * beta[t + 1][j]
                for j in range(n_states)
            ) / scales[t + 1]
            for i in range(n_states)
        )
        beta[t] = values

    gamma = []
    for t in range(length):
        gamma.append(_normalize(tuple(
            alpha[t][i] * beta[t][i] for i in range(n_states)
        )))

    xi = []
    for t in range(length - 1):
        values = tuple(
            tuple(
                alpha[t][i]
                * model.transition[i][j]
                * emissions[t + 1][j]
                * beta[t + 1][j]
                for j in range(n_states)
            )
            for i in range(n_states)
        )
        total = sum(sum(row) for row in values)
        if total <= 0.0 or not isfinite(total):
            raise ValueError("Invalid transition posterior")
        xi.append(tuple(tuple(value / total for value in row) for row in values))

    log_likelihood = sum(log(value) for value in scales)
    return gamma, xi, log_likelihood


def fit_baum_welch(
    sequences: Sequence[ObservationSequence],
    initial_model: HMMModel | None = None,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
    pseudocount: float = 1e-6,
) -> BaumWelchResult:
    """Learn initial, transition and emission probabilities from observations.

    None denotes a missing report: it contributes no emission count, but its
    position still participates in hidden-state transition inference.

    The initial distribution is estimated from the first-state posteriors.
    A positive pseudocount prevents learned rows from becoming all zero.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("pseudocount must be finite and positive")
    if not sequences or any(len(sequence) == 0 for sequence in sequences):
        raise ValueError("Provide at least one non-empty observation sequence")

    model = initial_model or HMMModel()

    # Validate every observation before starting the iterative procedure.
    for sequence in sequences:
        for observation in sequence:
            if observation is not None:
                model.observation_index(observation)

    history: list[float] = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        n_states = len(model.hidden_states)
        n_observations = len(model.observations)

        transition_counts = [
            [pseudocount for _ in range(n_states)] for _ in range(n_states)
        ]
        emission_counts = [
            [pseudocount for _ in range(n_observations)]
            for _ in range(n_states)
        ]

        total_log_likelihood = 0.0

        for sequence in sequences:
            gamma, xi, likelihood = _forward_backward(model, sequence)
            total_log_likelihood += likelihood

            for t, observation in enumerate(sequence):
                if observation is None:
                    continue
                obs_index = model.observation_index(observation)
                for state in range(n_states):
                    emission_counts[state][obs_index] += gamma[t][state]

            for t in range(len(sequence) - 1):
                for i in range(n_states):
                    for j in range(n_states):
                        transition_counts[i][j] += xi[t][i][j]

        history.append(total_log_likelihood)

        transition = tuple(
            _normalize(row) for row in transition_counts
        )
        emission = tuple(
            _normalize(row) for row in emission_counts
        )

        # Estimate the initial-state distribution from each sequence's
        # posterior probability at time step zero.
        initial_counts = [pseudocount for _ in range(n_states)]

        for sequence in sequences:
            gamma, _, _ = _forward_backward(model, sequence)

            for state in range(n_states):
                initial_counts[state] += gamma[0][state]

        initial = _normalize(initial_counts)

        model = HMMModel(
            hidden_states=model.hidden_states,
            observations=model.observations,
            initial=initial,
            transition=transition,
            emission=emission,
        )

        if len(history) >= 2:
            improvement = history[-1] - history[-2]
            if abs(improvement) <= tolerance:
                converged = True
                break

    # Evaluate the returned model as well, so the history includes its score.
    final_likelihood = sum(
        _forward_backward(model, sequence)[2] for sequence in sequences
    )
    if not history or final_likelihood != history[-1]:
        history.append(final_likelihood)

    return BaumWelchResult(
        model=model,
        log_likelihood_history=tuple(history),
        iterations=iteration,
        converged=converged,
    )
