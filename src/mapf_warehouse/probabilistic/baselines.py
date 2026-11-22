"""Simple baselines for evaluating HMM congestion-risk predictions."""

from math import isfinite

from mapf_warehouse.probabilistic.filter import HMMFilter
from mapf_warehouse.probabilistic.hmm import HMMModel, default_hmm_model


def static_risk(model: HMMModel | None = None) -> float:
    """Return a fixed congestion-risk estimate from initial probabilities."""
    selected_model = model if model is not None else default_hmm_model()
    return sum(
        probability
        for state, probability in zip(
            selected_model.hidden_states, selected_model.initial
        )
        if state != "FREE"
    )


def observation_only_risk(
    observation: str | None,
    model: HMMModel | None = None,
) -> float:
    """Estimate risk from one observation, without temporal filtering.

    A missing observation falls back to the model's initial risk.
    """
    selected_model = model if model is not None else default_hmm_model()

    if observation is None:
        return static_risk(selected_model)

    observation_index = selected_model.observation_index(observation)
    likelihoods = tuple(
        selected_model.initial[index]
        * selected_model.emission[index][observation_index]
        for index in range(len(selected_model.hidden_states))
    )
    total = sum(likelihoods)

    if total <= 0:
        return static_risk(selected_model)

    return sum(
        likelihoods[index] / total
        for index, state in enumerate(selected_model.hidden_states)
        if state != "FREE"
    )


def stationary_distribution(
    model: HMMModel | None = None,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 100_000,
) -> dict[str, float]:
    """Return a stationary distribution for the transition matrix.

    Damped power iteration also converges for periodic chains. If the chain is
    reducible, the result is the stationary mixture selected by ``initial``.
    """
    selected_model = model if model is not None else default_hmm_model()
    if not isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    distribution = tuple(selected_model.initial)
    for _ in range(max_iterations):
        transitioned = tuple(
            sum(
                distribution[i] * selected_model.transition[i][j]
                for i in range(len(distribution))
            )
            for j in range(len(distribution))
        )
        updated = tuple(
            0.5 * distribution[i] + 0.5 * transitioned[i]
            for i in range(len(distribution))
        )
        change = max(
            abs(updated[i] - distribution[i])
            for i in range(len(distribution))
        )
        if change <= tolerance:
            residual = tuple(
                sum(
                    updated[i] * selected_model.transition[i][j]
                    for i in range(len(updated))
                )
                for j in range(len(updated))
            )
            if max(
                abs(residual[i] - updated[i])
                for i in range(len(updated))
            ) <= 2 * tolerance:
                return dict(zip(selected_model.hidden_states, updated))
        distribution = updated

    raise RuntimeError(
        "Stationary distribution did not converge within max_iterations"
    )


def stationary_risk(model: HMMModel | None = None) -> float:
    """Return stationary probability of a non-FREE state."""
    return sum(
        probability
        for state, probability in stationary_distribution(model).items()
        if state != "FREE"
    )


class LastObservationRiskPredictor:
    """Carry forward the latest valid report for one segment.

    Before the first valid report, use the model's initial non-FREE prior.
    """

    def __init__(self, model: HMMModel | None = None) -> None:
        self.model = model if model is not None else default_hmm_model()
        self.last_observation: str | None = None

    def update(self, observation: str | None) -> float:
        """Use a new report when present, otherwise reuse the previous one."""
        if observation is not None:
            self.model.observation_index(observation)
            self.last_observation = observation
        if self.last_observation is None:
            return static_risk(self.model)
        return observation_only_risk(self.last_observation, self.model)

    def reset(self) -> None:
        """Forget the previous report for this segment."""
        self.last_observation = None


class HMMRiskPredictor:
    """Maintain an HMM belief and return its probability of congestion."""

    def __init__(self, model: HMMModel | None = None) -> None:
        self.model = model if model is not None else default_hmm_model()
        self.filter = HMMFilter(self.model)

    def update(self, observation: str | None) -> float:
        """Process the next report and return estimated congestion risk."""
        probabilities = self.filter.update(observation)
        return sum(
            probabilities[index]
            for index, state in enumerate(self.model.hidden_states)
            if state != "FREE"
        )

    def reset(self) -> None:
        """Reset the belief to the model's initial distribution."""
        self.filter.reset()
