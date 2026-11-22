"""JSON serialization helpers for trained HMM models."""

import json
from pathlib import Path
from typing import Any

from .hmm import HMMModel


def load_hmm_model(path: str | Path) -> HMMModel:
    """Load an HMM model from JSON, ignoring optional training metadata."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("HMM model JSON must contain an object")
    required = {"hidden_states", "observations", "initial", "transition", "emission"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"HMM model JSON is missing fields: {sorted(missing)}")
    try:
        return HMMModel(
            hidden_states=tuple(data["hidden_states"]),
            observations=tuple(data["observations"]),
            initial=tuple(data["initial"]),
            transition=tuple(tuple(row) for row in data["transition"]),
            emission=tuple(tuple(row) for row in data["emission"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid HMM model parameters in {path}: {exc}") from exc
