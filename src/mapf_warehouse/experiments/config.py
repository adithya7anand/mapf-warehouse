"""Validated, JSON-serializable experiment parameters."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation.random_seeds import derive_seed

ROOT = Path(__file__).resolve().parents[3]
MAPS = ("warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2")
CONDITIONS = ("no_risk", "hmm_risk", "oracle_planner", "oracle_system",
              "hmm_assignment", "hmm_planner")
POLICIES = ("nearest", "risk_aware", "tabular", "dqn", "double_dqn",
            "prior_only", "tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2",
            "busy_robot_wait")
# Drop-14 learners on the residual greedy prior: semi-MDP TD targets (tabular, DQN,
# Double DQN) or evolution-strategies policy search.
V2_LEARNERS = ("tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2")
# Policies that read the decision extras (busy-robot ETAs, map diameter). The
# extras use static distances only and change no decision of any other policy.
RICH_CONTEXT_POLICIES = (*V2_LEARNERS, "busy_robot_wait")
LEARNED_POLICIES = ("tabular", "dqn", "double_dqn", *V2_LEARNERS)
PLANNERS = ("whca_star", "ecbs", "ecbs_full_trip")


@dataclass(frozen=True)
class EpisodeConfig:
    map_name: str = "small"
    scenario: int = 1
    fleet_size: int = 4
    arrival_rate: float = 0.1
    warmup_steps: int = 0
    measurement_steps: int = 200
    drain_steps: int = 0
    max_steps: int = 400
    candidate_count: int = 3
    seed: int = 9000
    policy_seed: int = 19000
    policy: str = "risk_aware"
    policy_checkpoint: str | None = None
    policy_hidden_size: int = 32
    policy_risk_weight: float = 5.0
    planner: str = "whca_star"
    window_size: int = 8
    commit_steps: int = 1
    ecbs_weight: float = 1.5
    ecbs_max_high_level_nodes: int = 25
    risk_weight: float = 0.3
    risk_wait_penalty: float = 1.3
    condition: str = "hmm_risk"
    missing_probability: float = 0.1
    delay_probability: float = 0.2
    stall_threshold: int = 20
    planning_timeout_seconds: float = 60.0
    episode_timeout_seconds: float = 600.0
    risk_model_path: str | None = None
    transition: tuple = HMMModel().transition
    emission: tuple = HMMModel().emission
    initial: tuple = HMMModel().initial
    score_estimator: bool = False

    def __post_init__(self) -> None:
        for key in ("scenario", "fleet_size", "measurement_steps", "max_steps",
                    "candidate_count", "policy_hidden_size", "window_size", "commit_steps",
                    "ecbs_max_high_level_nodes", "stall_threshold"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("warmup_steps", "drain_steps", "seed", "policy_seed"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("arrival_rate", "policy_risk_weight", "risk_weight", "risk_wait_penalty"):
            value = getattr(self, key)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key in ("missing_probability", "delay_probability"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        for key in ("planning_timeout_seconds", "episode_timeout_seconds"):
            if not isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.map_name not in ("small", *MAPS):
            raise ValueError(f"unknown map {self.map_name!r}")
        if self.condition not in CONDITIONS or self.policy not in POLICIES:
            raise ValueError("unknown condition or policy")
        if self.planner not in PLANNERS:
            raise ValueError("unknown planner")
        if self.commit_steps > self.window_size:
            raise ValueError("commit_steps cannot exceed window_size")
        if not isfinite(self.ecbs_weight) or self.ecbs_weight < 1:
            raise ValueError("ecbs_weight must be finite and >= 1")
        if self.planner == "ecbs_full_trip" and self.risk_wait_penalty:
            raise ValueError("ecbs_full_trip requires risk_wait_penalty=0")
        if self.policy in LEARNED_POLICIES and not self.policy_checkpoint:
            raise ValueError("learned-policy evaluation requires a checkpoint")
        model = self.hidden_model()
        object.__setattr__(self, "transition", model.transition)
        object.__setattr__(self, "emission", model.emission)
        object.__setattr__(self, "initial", model.initial)

    @property
    def arrival_horizon(self) -> int:
        return self.warmup_steps + self.measurement_steps

    def hidden_model(self) -> HMMModel:
        return HMMModel(transition=self.transition, emission=self.emission, initial=self.initial)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def streams(self) -> dict[str, int]:
        congestion = derive_seed(self.seed, "congestion")
        return {
            "tasks": derive_seed(self.seed, "tasks"),
            "hidden_states": derive_seed(congestion, "state"),
            "sensor_emissions": derive_seed(congestion, "emission"),
            "sensor_dropout": derive_seed(congestion, "dropout"),
            "movement_delays": derive_seed(self.seed, "movement"),
            "policy": self.policy_seed,
        }

    def inputs(self, root: Path = ROOT) -> list[Path]:
        paths = []
        if self.map_name != "small":
            paths.extend([
                root / "data/movingai" / f"{self.map_name}.map",
                root / "data/movingai" / f"{self.map_name}-random-{self.scenario}.scen",
                root / "results/m3_d5_proposal_maps/segment_mappings"
                / f"segment_mapping_{self.map_name}.csv",
            ])
        for path in (self.risk_model_path, self.policy_checkpoint):
            if path:
                paths.append(root / path)
        return paths
