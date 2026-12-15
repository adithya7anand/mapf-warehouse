"""Forward filtering, including missing robot reports."""
from dataclasses import dataclass
from math import isfinite

from .hmm import HMMModel


def _normalize(values):
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("belief values must be finite and non-negative")
    total = sum(values)
    if not isfinite(total) or total <= 0:
        raise ValueError("Cannot normalize probabilities without a finite positive total")
    return tuple(v / total for v in values)

@dataclass
class HMMFilter:
    """Maintain P(hidden aisle state); None means no observation was received."""
    model: HMMModel
    belief: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.belief is None:
            self.belief = tuple(self.model.initial)
        else:
            if len(self.belief) != len(self.model.hidden_states):
                raise ValueError("belief must have one value per hidden state")
            self.belief = _normalize(self.belief)

    def reset(self):
        self.belief = tuple(self.model.initial)
        return self.belief

    def _prediction(self):
        predicted = tuple(
            sum(self.belief[i] * self.model.transition[i][j]
                for i in range(len(self.model.hidden_states)))
            for j in range(len(self.model.hidden_states))
        )
        return _normalize(predicted)

    def predict(self):
        """Predict state distribution one step ahead, without a report."""
        self.belief = self._prediction()
        return self.belief

    def update(self, observation: str | None):
        """Predict, then condition on observation; None performs prediction only."""
        if observation is None:
            return self.predict()
        obs_index = self.model.observation_index(observation)
        predicted = self._prediction()
        weighted = tuple(
            predicted[i] * self.model.emission[i][obs_index]
            for i in range(len(self.model.hidden_states))
        )
        self.belief = _normalize(weighted)
        return self.belief

    def probabilities(self) -> dict[str, float]:
        return dict(zip(self.model.hidden_states, self.belief))

    def risk_map(self) -> dict[str, float]:
        probs = self.probabilities()
        return {
            "P(congested)": probs.get("CONGESTED", 0.0),
            "P(blocked)": probs.get("BLOCKED", 0.0),
        }
