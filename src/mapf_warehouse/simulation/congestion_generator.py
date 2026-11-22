"""Reproducible synthetic congestion observations for warehouse cells."""

import random
from collections.abc import Hashable, Mapping

from mapf_warehouse.models.warehouse import Position
from mapf_warehouse.probabilistic.hmm import (
    HMMModel,
    default_hmm_model,
)
from mapf_warehouse.simulation.random_seeds import derive_seed


class CongestionGenerator:
    """Generate observations from per-cell or shared segment HMM processes."""

    def __init__(
        self,
        model: HMMModel | None = None,
        seed: int | None = None,
        missing_probability: float = 0.0,
        cell_to_segment: Mapping[Position, Hashable] | None = None,
    ) -> None:
        if not 0.0 <= missing_probability <= 1.0:
            raise ValueError("missing_probability must be between 0 and 1")

        self.model = model if model is not None else default_hmm_model()
        self.seed = seed
        self._state_random = random.Random(derive_seed(seed, "state"))
        self._emission_random = random.Random(derive_seed(seed, "emission"))
        self._dropout_random = random.Random(derive_seed(seed, "dropout"))
        self.missing_probability = missing_probability
        self.cell_to_segment = dict(cell_to_segment or {})
        self._states: dict[Hashable, int] = {}

    def _state_key(self, position: Position) -> Hashable:
        """Return the shared segment key, or the cell itself if unmapped."""
        return self.cell_to_segment.get(position, position)

    def _sample(self, probabilities: tuple[float, ...]) -> int:
        """Sample an index from a probability distribution."""
        value = self._state_random.random()
        cumulative = 0.0

        for index, probability in enumerate(probabilities):
            cumulative += probability
            if value < cumulative:
                return index

        return len(probabilities) - 1

    def _sample_emission(self, probabilities: tuple[float, ...]) -> int:
        value = self._emission_random.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if value < cumulative:
                return index
        return len(probabilities) - 1

    def _sample_emission(self, probabilities: tuple[float, ...]) -> int:
        value = self._emission_random.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if value < cumulative:
                return index
        return len(probabilities) - 1

    def advance(self, position: Position) -> str:
        """Advance one hidden state by a single simulation tick."""
        state_key = self._state_key(position)
        if state_key not in self._states:
            self._states[state_key] = self._sample(self.model.initial)
        else:
            current_state = self._states[state_key]
            self._states[state_key] = self._sample(
                self.model.transition[current_state]
            )
        return self.model.hidden_states[self._states[state_key]]

    def report(self, position: Position) -> str | None:
        """Sample a noisy report for the current state without advancing time."""
        state_key = self._state_key(position)
        if state_key not in self._states:
            raise KeyError(f"No hidden state exists for position: {position}")
        state = self._states[state_key]
        if self._dropout_random.random() < self.missing_probability:
            return None
        observation_index = self._sample_emission(self.model.emission[state])
        return self.model.observations[observation_index]

    def observe(self, position: Position) -> str | None:
        """Advance one tick and return CLEAR, BUSY, STUCK, or a missing report."""
        self.advance(position)
        return self.report(position)

    def hidden_state_at(self, position: Position) -> str:
        """Return the current hidden state without changing it."""
        state_key = self._state_key(position)

        if state_key not in self._states:
            raise KeyError(f"No hidden state exists for position: {position}")

        return self.model.hidden_states[self._states[state_key]]

    def reset(self, seed: int | None = None) -> None:
        """Reset states and replay the named streams from the selected seed."""
        if seed is not None:
            self.seed = seed
        self._state_random.seed(derive_seed(self.seed, "state"))
        self._emission_random.seed(derive_seed(self.seed, "emission"))
        self._dropout_random.seed(derive_seed(self.seed, "dropout"))
        self._states.clear()