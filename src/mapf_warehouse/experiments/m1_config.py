"""Frozen E1–E3 experiment settings; evaluation never chooses model parameters."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from mapf_warehouse.experiments.config import MAPS, ROOT
from mapf_warehouse.probabilistic.hmm import HMMModel


@dataclass(frozen=True)
class M1Config:
    training_seeds: tuple[int, ...] = (10000, 10001, 10002)
    selection_seed: int = 9000
    validation_seeds: tuple[int, ...] = (9000, 9001, 9002, 9003, 9004)
    evaluation_seeds: tuple[int, ...] = (20000, 20001, 20002, 20003, 20004)
    restart_seeds: tuple[int, ...] = (31000, 31001, 31002, 31003, 31004)
    noise_levels: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    missing_probabilities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75)
    training_missing_probability: float = 0.1
    training_length: int = 200
    training_segments: int = 8
    learning_lengths: tuple[int, ...] = (50, 200)
    learning_segments: tuple[int, ...] = (2, 8, 24)
    max_iterations: int = 80
    tolerance_per_tick: float = 1e-6
    fit_timeout_seconds: float = 120
    evaluation_steps: int = 200
    synthetic_segments: int = 8
    maps: tuple[str, ...] = MAPS
    fleets: tuple[int, ...] = (4, 8, 16)
    report_radii: tuple[int, ...] = (0, 1, 2)
    map_missing_probability: float = 0.1
    map_steps: int = 200
    calibration_bins: int = 10
    evaluation_timeout_seconds: float = 120
    budget_seconds: float = 7200
    transition: tuple = HMMModel().transition
    emission: tuple = HMMModel().emission
    initial: tuple = HMMModel().initial

    def __post_init__(self):
        for field in ("training_seeds", "validation_seeds", "evaluation_seeds", "restart_seeds",
                      "noise_levels", "missing_probabilities", "learning_lengths", "learning_segments",
                      "maps", "fleets", "report_radii"):
            values = tuple(getattr(self, field))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{field} must be nonempty and unique")
            object.__setattr__(self, field, values)
        for field in ("training_length", "training_segments", "max_iterations", "evaluation_steps",
                      "synthetic_segments", "map_steps", "calibration_bins"):
            self._integer(getattr(self, field), field, minimum=1)
        for field in ("training_seeds", "validation_seeds", "evaluation_seeds", "restart_seeds",
                      "learning_lengths", "learning_segments", "fleets", "report_radii"):
            minimum = 1 if field in ("learning_lengths", "learning_segments", "fleets") else 0
            for value in getattr(self, field):
                self._integer(value, field, minimum)
        self._integer(self.selection_seed, "selection_seed", 0)
        groups = [set(self.training_seeds), set(self.validation_seeds), set(self.evaluation_seeds)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("training, validation and evaluation seeds must be disjoint")
        if self.selection_seed not in self.validation_seeds:
            raise ValueError("selection_seed must belong to validation seeds")
        for probability in (*self.noise_levels, *self.missing_probabilities,
                            self.training_missing_probability, self.map_missing_probability):
            if not 0 <= probability <= 1:
                raise ValueError("probabilities must be in [0,1]")
        # Canonical keys must agree between JSON integers (0) and floats (0.0).
        object.__setattr__(self, "noise_levels", tuple(map(float, self.noise_levels)))
        object.__setattr__(self, "missing_probabilities", tuple(map(float, self.missing_probabilities)))
        if 0.0 not in self.noise_levels:
            raise ValueError("noise_levels must include zero for map transfer")
        if set(self.maps) - set(MAPS):
            raise ValueError("unknown proposal map")
        for field in ("tolerance_per_tick", "fit_timeout_seconds", "evaluation_timeout_seconds", "budget_seconds"):
            value = getattr(self, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        model = self.model()
        for field in ("transition", "emission", "initial"):
            object.__setattr__(self, field, getattr(model, field))

    @staticmethod
    def _integer(value, name, minimum):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    def model(self):
        return HMMModel(transition=self.transition, emission=self.emission, initial=self.initial)

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    def inputs(self, root: Path = ROOT):
        return [path for name in self.maps for path in (
            root / "data/movingai" / f"{name}.map",
            root / "results/m3_d5_proposal_maps/segment_mappings" / f"segment_mapping_{name}.csv",
        )]


def smoke_config():
    return M1Config(training_seeds=(10000,), validation_seeds=(9000,), evaluation_seeds=(20000,),
                    restart_seeds=(31000,), noise_levels=(0.0,), missing_probabilities=(0.0, 0.5),
                    training_length=12, training_segments=2, learning_lengths=(8,), learning_segments=(2,),
                    max_iterations=2, evaluation_steps=12, synthetic_segments=2,
                    fleets=(4,), report_radii=(1,), map_steps=5, budget_seconds=25,
                    fit_timeout_seconds=3, evaluation_timeout_seconds=5)
