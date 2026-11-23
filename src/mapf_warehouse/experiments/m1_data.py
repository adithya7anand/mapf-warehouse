"""Paired HMM logs and controlled patrol sensing, with no policy feedback."""

import csv
import hashlib
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation.random_seeds import derive_seed


@dataclass
class SensorLog:
    states: np.ndarray
    reports: np.ndarray
    dropout_draws: np.ndarray

    def observed(self, missing: float, eligible=None):
        mask = self.dropout_draws >= missing
        if eligible is not None:
            mask = mask & eligible
        return np.where(mask, self.reports, -1)

    def hashes(self):
        return {key: hashlib.sha256(value.tobytes()).hexdigest()
                for key, value in vars(self).items()}


def simulate_log(model: HMMModel, seed: int, steps: int, segments: int, *, stream: str) -> SensorLog:
    """Draw every segment/time potential report, including unobserved ones.

    Fixed dimensions/seed share hidden states across emission-noise levels.
    Reports use common uniform draws; missingness is a nested independent mask.
    """
    if steps < 1 or segments < 1:
        raise ValueError("steps and segments must be positive")
    hidden = np.random.default_rng(derive_seed(seed, stream + ":hidden"))
    emission = np.random.default_rng(derive_seed(seed, stream + ":emission"))
    dropout = np.random.default_rng(derive_seed(seed, stream + ":dropout"))
    transition_cdf = np.cumsum(model.transition, axis=1)
    emission_cdf = np.cumsum(model.emission, axis=1)
    states = np.empty((steps, segments), dtype=np.int8)
    states[0] = np.minimum((hidden.random((segments, 1)) >= np.cumsum(model.initial)).sum(1), 2)
    for tick in range(1, steps):
        states[tick] = np.minimum((hidden.random((segments, 1))
                                  >= transition_cdf[states[tick - 1]]).sum(1), 2)
    reports = np.minimum((emission.random((steps, segments, 1)) >= emission_cdf[states]).sum(2), 2)
    return SensorLog(states, reports.astype(np.int8), dropout.random((steps, segments)))


@lru_cache(maxsize=4)
def map_geometry(name: str, root: Path = ROOT):
    warehouse = load_map(root / "data/movingai" / f"{name}.map")
    path = root / "results/m3_d5_proposal_maps/segment_mappings" / f"segment_mapping_{name}.csv"
    with path.open(newline="") as stream:
        mapping = {(int(r["row"]), int(r["col"])): r["segment_id"] for r in csv.DictReader(stream)}
    validate_aisle_segments(warehouse, mapping)
    ids = sorted(set(mapping.values()))
    index = {sid: i for i, sid in enumerate(ids)}
    return warehouse, {p: index[sid] for p, sid in mapping.items()}, ids


def patrol_eligibility(name: str, seed: int, steps: int, fleet: int, radius: int,
                       *, root: Path = ROOT):
    """Non-backtracking random patrols; robots may overlap in this sensing fixture.

    Each robot has its own RNG and starts without replacement via a common
    cell permutation, so fleet prefixes and radius masks are nested exactly.
    """
    warehouse, mapping, ids = map_geometry(name, root)
    starts = sorted(mapping)
    random.Random(derive_seed(seed, name + ":starts")).shuffle(starts)
    if fleet > len(starts):
        raise ValueError("fleet exceeds passable cells")
    positions, previous = starts[:fleet], [None] * fleet
    rngs = [random.Random(derive_seed(seed, f"{name}:robot:{i}")) for i in range(fleet)]
    eligible = np.zeros((steps, len(ids)), dtype=bool)
    trace = hashlib.sha256()
    neighborhood = {}
    for tick in range(steps):
        trace.update(np.asarray(positions, dtype=np.int32).tobytes())
        for position in positions:
            if position not in neighborhood:
                r, c = position
                neighborhood[position] = tuple({mapping[(r + dr, c + dc)]
                    for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)
                    if abs(dr) + abs(dc) <= radius and (r + dr, c + dc) in mapping})
            eligible[tick, list(neighborhood[position])] = True
        for index, position in enumerate(positions):
            neighbors = warehouse.get_neighbors(position)
            choices = [p for p in neighbors if p != previous[index]] or neighbors
            positions[index], previous[index] = rngs[index].choice(choices) if choices else position, position
    return eligible, trace.hexdigest()
