
"""Discrete HMM model for warehouse aisle congestion."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

HIDDEN_STATES = ("FREE", "CONGESTED", "BLOCKED")
OBSERVATIONS = ("CLEAR", "BUSY", "STUCK")


def _vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate and normalize the representation of a probability vector."""
    result = tuple(float(v) for v in values)

    if not result or any(
        not isfinite(v) or v < 0.0 or v > 1.0
        for v in result
    ):
        raise ValueError(
            f"{name} must contain finite probabilities between 0 and 1"
        )

    if abs(sum(result) - 1.0) > 1e-9:
        raise ValueError(
            f"{name} must sum to 1.0; got {sum(result)}"
        )

    return result


@dataclass(frozen=True)
class HMMModel:
    """
    Discrete Hidden Markov Model.

    transition[i][j] = P(next state=j | current state=i)
    emission[i][j] = P(observation=j | state=i)
    """

    hidden_states: tuple[str, ...] = HIDDEN_STATES
    observations: tuple[str, ...] = OBSERVATIONS

    initial: tuple[float, ...] = (0.70, 0.20, 0.10)

    transition: tuple[tuple[float, ...], ...] = (
        (0.80, 0.17, 0.03),
        (0.20, 0.65, 0.15),
        (0.10, 0.25, 0.65),
    )

    emission: tuple[tuple[float, ...], ...] = (
        (0.85, 0.12, 0.03),
        (0.15, 0.70, 0.15),
        (0.05, 0.15, 0.80),
    )

    def __post_init__(self):
        n = len(self.hidden_states)
        m = len(self.observations)

        if n == 0 or len(set(self.hidden_states)) != n:
            raise ValueError(
                "hidden_states must be non-empty and unique"
            )

        if m == 0 or len(set(self.observations)) != m:
            raise ValueError(
                "observations must be non-empty and unique"
            )

        initial = _vector(self.initial, "initial")

        if len(initial) != n:
            raise ValueError(
                "initial must have one value per hidden state"
            )

        transition = tuple(
            _vector(row, f"transition row {i}")
            for i, row in enumerate(self.transition)
        )

        if len(transition) != n or any(
            len(row) != n for row in transition
        ):
            raise ValueError(
                "transition must be a square matrix matching hidden states"
            )

        emission = tuple(
            _vector(row, f"emission row {i}")
            for i, row in enumerate(self.emission)
        )

        if len(emission) != n or any(
            len(row) != m for row in emission
        ):
            raise ValueError(
                "emission must have one row per state "
                "and one column per observation"
            )

        object.__setattr__(self, "initial", initial)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "emission", emission)

    def observation_index(self, observation: str) -> int:
        """Return the index of an observation."""
        try:
            return self.observations.index(observation)
        except ValueError as exc:
            raise ValueError(
                f"Unknown observation: {observation!r}"
            ) from exc


def _unique_argmax(
    values: Sequence[float],
    name: str,
) -> int:
    """Return the unique maximum index or reject ambiguous identification."""
    maximum = max(values)

    winners = [
        i
        for i, value in enumerate(values)
        if abs(value - maximum) <= 1e-12
    ]

    if len(winners) != 1:
        raise ValueError(
            f"Ambiguous state identification using {name}"
        )

    return winners[0]


def canonicalize_states(model: HMMModel) -> HMMModel:
    """
    Return a new HMM with canonical warehouse state ordering.

    FREE:
        State with the strongest CLEAR emission probability.

    BLOCKED:
        State with the strongest STUCK emission probability.

    CONGESTED:
        The remaining state.

    Reorders the initial distribution, transition matrix and
    emission matrix consistently.

    The original model remains unchanged.
    """

    required_states = HIDDEN_STATES
    required_observations = ("CLEAR", "STUCK")

    if len(model.hidden_states) != 3:
        raise ValueError(
            "Canonical identification requires exactly 3 states"
        )

    if not all(
        observation in model.observations
        for observation in required_observations
    ):
        raise ValueError(
            "Model must contain CLEAR and STUCK observations"
        )

    clear_index = model.observation_index("CLEAR")
    stuck_index = model.observation_index("STUCK")

    free_index = _unique_argmax(
        [
            model.emission[i][clear_index]
            for i in range(3)
        ],
        "CLEAR emission",
    )

    blocked_index = _unique_argmax(
        [
            model.emission[i][stuck_index]
            for i in range(3)
        ],
        "STUCK emission",
    )

    if free_index == blocked_index:
        raise ValueError(
            "FREE and BLOCKED cannot be identified as distinct states"
        )

    congested_index = next(
        i
        for i in range(3)
        if i not in (free_index, blocked_index)
    )

    # New order: FREE, CONGESTED, BLOCKED.
    order = (
        free_index,
        congested_index,
        blocked_index,
    )

    # Reorder initial-state probabilities.
    initial = tuple(
        model.initial[i]
        for i in order
    )

    # Reorder both rows and columns of the transition matrix.
    transition = tuple(
        tuple(
            model.transition[i][j]
            for j in order
        )
        for i in order
    )

    # Reorder emission matrix rows.
    emission = tuple(
        model.emission[i]
        for i in order
    )

    return HMMModel(
        hidden_states=required_states,
        observations=model.observations,
        initial=initial,
        transition=transition,
        emission=emission,
    )


def default_hmm_model() -> HMMModel:
    """Return illustrative initial parameters, not learned or measured data."""
    return HMMModel()
