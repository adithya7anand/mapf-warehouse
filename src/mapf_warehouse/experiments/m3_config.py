"""Frozen Drop 6 (M3 E6–E8) routing-study settings.

E6 executes one-shot MovingAI instances under live hidden congestion, E7
varies one routing parameter at a time and replicates the historical static
risk failure, and E8 compares planners with CBS on small map windows. The
pilot uses validation seeds and scenario files only; final runs use reserved
evaluation seeds and must match a committed JSON configuration.
"""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from mapf_warehouse.experiments.config import MAPS, ROOT
from mapf_warehouse.probabilistic.hmm import HMMModel

LIVE_PLANNERS = ("ca_star", "whca_star", "ecbs")
CONDITIONS = ("no_risk", "hmm_risk", "oracle_risk")
STATIC_PLANNERS = ("whca_star", "ecbs", "ecbs_full_trip")
SNAPSHOT_DIRECTORY = "results/m3_d5_proposal_maps/segment_risk_c2"
MAPPING_DIRECTORY = "results/m3_d5_proposal_maps/segment_mappings"


@dataclass(frozen=True)
class M3Config:
    validation_seeds: tuple[int, ...] = (9000, 9001, 9002, 9003, 9004)
    evaluation_seeds: tuple[int, ...] = tuple(range(20000, 20010))
    maps: tuple[str, ...] = MAPS
    validation_scenarios: tuple[int, ...] = (21, 22, 23, 24, 25)
    evaluation_scenarios: tuple[int, ...] = tuple(range(1, 11))
    pilot_instances: int = 1
    # E6: live one-shot routing. Instance i pairs scenario file i with seed i.
    fleets: tuple[int, ...] = (4, 8)
    planners: tuple[str, ...] = LIVE_PLANNERS
    conditions: tuple[str, ...] = ("no_risk", "hmm_risk", "oracle_risk")
    window_size: int = 8
    commit_steps: int = 1
    ecbs_weight: float = 1.5
    ecbs_max_high_level_nodes: int = 25
    risk_weight: float = 0.3
    risk_wait_penalty: float = 1.3
    delay_probability: float = 0.2
    missing_probability: float = 0.1
    risk_model_path: str = "results/hmm_segment_learning_m1_c3/learned_model.json"
    congestion_warmup_steps: int = 20
    max_steps: int = 1000
    stall_threshold: int = 20
    planning_timeout_seconds: float = 5.0
    episode_timeout_seconds: float = 300.0
    # E7: one-factor live sweeps on the first sweep_instances E6 instances.
    sweep_fleet: int = 8
    sweep_instances: int = 5
    sweep_windows: tuple[int, ...] = (4, 16)
    sweep_commits: tuple[int, ...] = (2, 4)
    sweep_ecbs_weights: tuple[float, ...] = (1.1, 1.2)
    sweep_risk_weights: tuple[float, ...] = (1.0, 2.0, 5.0)
    # E7: static-risk replication of the historical D5-C4 failure.
    static_validation_scenarios: tuple[int, ...] = (21, 22)
    static_scenarios: tuple[int, ...] = (1, 2, 3, 4, 5)
    static_agents: int = 2
    static_planners: tuple[str, ...] = STATIC_PLANNERS
    static_risk_weights: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0)
    static_wait_penalties: tuple[float, ...] = (0.0, 1.3)
    static_window_size: int = 8
    static_commit_steps: int = 4
    static_ecbs_weight: float = 1.2
    static_max_steps: int = 2000
    static_timeout_seconds: float = 60.0
    # E8: small proposal-map windows with nested 2..6 robot instances.
    small_fleets: tuple[int, ...] = (2, 3, 4, 5, 6)
    small_windows_per_seed: int = 5
    pilot_small_seeds: int = 3
    pilot_small_windows: int = 2
    small_rows: int = 12
    small_cols: int = 24
    small_ecbs_weights: tuple[float, ...] = (1.1, 1.2, 1.5)
    small_window_size: int = 8
    small_max_steps: int = 300
    cbs_max_high_level_nodes: int = 5000
    reference_timeout_seconds: float = 20.0
    small_timeout_seconds: float = 20.0
    budget_seconds: float = 6000.0
    transition: tuple = HMMModel().transition
    emission: tuple = HMMModel().emission
    initial: tuple = HMMModel().initial

    def __post_init__(self) -> None:
        tuples = ("validation_seeds", "evaluation_seeds", "maps", "validation_scenarios",
                  "evaluation_scenarios", "fleets", "planners", "conditions", "sweep_windows",
                  "sweep_commits", "sweep_ecbs_weights", "sweep_risk_weights",
                  "static_validation_scenarios", "static_scenarios", "static_planners",
                  "static_risk_weights", "static_wait_penalties", "small_fleets",
                  "small_ecbs_weights")
        for field in tuples:
            values = tuple(getattr(self, field))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{field} must be nonempty and unique")
            object.__setattr__(self, field, values)
        for field in ("validation_seeds", "evaluation_seeds"):
            for value in getattr(self, field):
                _integer(value, field, 0)
        for field in ("validation_scenarios", "evaluation_scenarios",
                      "static_validation_scenarios", "static_scenarios"):
            for value in getattr(self, field):
                _integer(value, field, 1)
                if value > 25:
                    raise ValueError(f"{field} must name MovingAI random scenario files 1..25")
        for field in ("fleets", "sweep_windows", "sweep_commits", "small_fleets"):
            for value in getattr(self, field):
                _integer(value, field, 1)
        for field in ("pilot_instances", "window_size", "commit_steps", "ecbs_max_high_level_nodes",
                      "congestion_warmup_steps", "max_steps", "stall_threshold", "sweep_fleet",
                      "sweep_instances", "static_agents", "static_window_size",
                      "static_commit_steps", "static_max_steps", "small_rows", "small_cols",
                      "small_window_size", "small_max_steps", "cbs_max_high_level_nodes",
                      "small_windows_per_seed", "pilot_small_seeds", "pilot_small_windows"):
            _integer(getattr(self, field), field, 0 if field == "congestion_warmup_steps" else 1)
        if set(self.validation_seeds) & set(self.evaluation_seeds):
            raise ValueError("validation and evaluation seeds must be disjoint")
        if set(self.validation_scenarios) & set(self.evaluation_scenarios):
            raise ValueError("validation and evaluation scenario files must be disjoint")
        if set(self.static_validation_scenarios) & set(self.static_scenarios):
            raise ValueError("static validation and replication scenarios must be disjoint")
        if len(self.evaluation_seeds) != len(self.evaluation_scenarios):
            raise ValueError("each evaluation scenario file needs one paired congestion seed")
        if len(self.validation_seeds) != len(self.validation_scenarios):
            raise ValueError("each validation scenario file needs one paired congestion seed")
        if self.pilot_instances > len(self.validation_scenarios):
            raise ValueError("pilot_instances exceeds the validation scenario count")
        if self.pilot_small_seeds > len(self.validation_seeds):
            raise ValueError("pilot_small_seeds exceeds the validation seed count")
        if self.sweep_instances > len(self.evaluation_scenarios):
            raise ValueError("sweep_instances exceeds the evaluation scenario count")
        if self.sweep_fleet not in self.fleets:
            raise ValueError("sweep_fleet must be an E6 fleet so E6 supplies the reference runs")
        if set(self.maps) - set(MAPS):
            raise ValueError("unknown proposal map")
        if set(self.planners) - set(LIVE_PLANNERS) or set(self.conditions) - set(CONDITIONS):
            raise ValueError("unknown live planner or risk condition")
        if not {"whca_star", "ecbs"} <= set(self.planners):
            raise ValueError("E7 sweeps need both rolling planners in the E6 design")
        if "no_risk" not in self.conditions or "hmm_risk" not in self.conditions:
            raise ValueError("E6 needs no_risk and hmm_risk; E7 reuses both as references")
        if set(self.static_planners) - set(STATIC_PLANNERS):
            raise ValueError("unknown static planner")
        if self.commit_steps > self.window_size or self.static_commit_steps > self.static_window_size:
            raise ValueError("commit_steps cannot exceed window_size")
        if any(h > self.window_size for h in self.sweep_commits):
            raise ValueError("swept commit intervals cannot exceed the default window")
        if any(self.commit_steps > w for w in self.sweep_windows):
            raise ValueError("swept windows must allow the default commit interval")
        if self.window_size in self.sweep_windows or self.commit_steps in self.sweep_commits:
            raise ValueError("sweep levels exclude the E6 default, which is the shared reference")
        if self.ecbs_weight in self.sweep_ecbs_weights or self.risk_weight in self.sweep_risk_weights:
            raise ValueError("sweep levels exclude the E6 default, which is the shared reference")
        if 0.0 in self.sweep_risk_weights:
            raise ValueError("beta=0 is the E6 no_risk run; do not duplicate it")
        for value in (self.ecbs_weight, self.static_ecbs_weight, *self.sweep_ecbs_weights,
                      *self.small_ecbs_weights):
            if not isfinite(value) or value < 1:
                raise ValueError("ECBS weights must be finite and >= 1")
        for value in (self.risk_weight, self.risk_wait_penalty, *self.sweep_risk_weights,
                      *self.static_risk_weights, *self.static_wait_penalties):
            if not isfinite(value) or value < 0:
                raise ValueError("risk weights and wait penalties must be finite and nonnegative")
        for field in ("delay_probability", "missing_probability"):
            if not 0 <= getattr(self, field) <= 1:
                raise ValueError(f"{field} must be in [0, 1]")
        for field in ("planning_timeout_seconds", "episode_timeout_seconds", "static_timeout_seconds",
                      "reference_timeout_seconds", "small_timeout_seconds", "budget_seconds"):
            value = getattr(self, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        if self.static_agents < 2 or min(self.small_fleets) < 2:
            raise ValueError("multi-agent studies need at least two robots")
        if 2 * max(self.small_fleets) > self.small_rows * self.small_cols:
            raise ValueError("small windows are too small for unique starts and goals")
        for field in ("static_risk_weights", "static_wait_penalties", "sweep_risk_weights",
                      "sweep_ecbs_weights", "small_ecbs_weights"):
            object.__setattr__(self, field, tuple(float(v) for v in getattr(self, field)))
        for field in ("ecbs_weight", "risk_weight", "risk_wait_penalty", "static_ecbs_weight"):
            object.__setattr__(self, field, float(getattr(self, field)))
        model = self.model()
        for field in ("transition", "emission", "initial"):
            object.__setattr__(self, field, getattr(model, field))

    def model(self) -> HMMModel:
        return HMMModel(transition=self.transition, emission=self.emission, initial=self.initial)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def inputs(self, root: Path = ROOT) -> list[Path]:
        scenarios = sorted({*self.validation_scenarios, *self.evaluation_scenarios,
                            *self.static_validation_scenarios, *self.static_scenarios})
        paths = [root / self.risk_model_path]
        for name in self.maps:
            paths += [root / "data/movingai" / f"{name}.map",
                      root / MAPPING_DIRECTORY / f"segment_mapping_{name}.csv",
                      root / SNAPSHOT_DIRECTORY / f"segment_hmm_{name}.csv"]
            paths += [root / "data/movingai" / f"{name}-random-{s}.scen" for s in scenarios]
        return paths


def _integer(value, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def smoke_config() -> M3Config:
    """Tiny end-to-end run on validation inputs; exercises every job kind."""
    return M3Config(
        validation_seeds=(9000,), evaluation_seeds=(20000,), maps=(MAPS[0],),
        validation_scenarios=(21,), evaluation_scenarios=(1,), fleets=(2,),
        sweep_fleet=2, sweep_instances=1, sweep_windows=(4,), sweep_commits=(2,),
        sweep_ecbs_weights=(1.2,), sweep_risk_weights=(5.0,), max_steps=12,
        congestion_warmup_steps=2, static_validation_scenarios=(21,), static_scenarios=(1,),
        static_risk_weights=(0.0, 5.0), static_wait_penalties=(0.0,), static_max_steps=40,
        small_fleets=(2, 3), small_windows_per_seed=1, pilot_small_seeds=1, pilot_small_windows=1,
        small_rows=8, small_cols=12, small_max_steps=40,
        cbs_max_high_level_nodes=200, reference_timeout_seconds=5, small_timeout_seconds=5,
        planning_timeout_seconds=2, episode_timeout_seconds=10, static_timeout_seconds=5,
        budget_seconds=25,
    )
