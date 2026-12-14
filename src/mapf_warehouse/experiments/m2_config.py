"""Frozen E4–E5 settings: learner training on the small map, then held-out evaluation.

Training uses episode seeds derived from the protocol's training seeds. Checkpoints
and hyperparameters are chosen on validation seeds only. Held-out evaluation seeds
never enter training or selection.
"""

import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

from mapf_warehouse.experiments.config import MAPS, ROOT, EpisodeConfig
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation.random_seeds import derive_seed

V1_ALGORITHMS = ("tabular", "dqn", "double_dqn")
# Drop-14 learners on the residual greedy prior (semi-MDP TD targets or
# evolution-strategies policy search).
V2_ALGORITHMS = ("tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2")
ALGORITHMS = V1_ALGORITHMS + V2_ALGORITHMS
BASELINES = ("nearest", "risk_aware")
SELECTION_METRIC = "validation_mean_reward"

TABULAR_KEYS = {"learning_rate", "discount", "epsilon", "epsilon_min", "epsilon_decay"}
DQN_KEYS = {
    "hidden_size", "learning_rate", "discount", "replay_capacity", "batch_size",
    "target_update_frequency", "epsilon_start", "epsilon_end", "epsilon_decay_steps",
    "reward_scale", "huber_delta", "gradient_clip_norm",
}
_V2_SHARED_KEYS = {
    "learning_rate", "discount", "epsilon_start", "epsilon_end", "epsilon_decay_episodes",
    "reward_scale", "prior_scale", "wait_margin", "max_hold",
}
TABULAR_V2_KEYS = _V2_SHARED_KEYS | {"min_visits", "value_warmup_episodes"}
DQN_V2_KEYS = _V2_SHARED_KEYS | {
    "hidden_size", "replay_capacity", "batch_size", "target_update_frequency",
    "learning_starts", "huber_delta", "gradient_clip_norm", "advantage_l2",
    "value_warmup_episodes", "value_warmup_steps",
}
ES_V2_KEYS = {"sigma", "learning_rate", "population", "reward_scale", "prior_scale",
              "wait_margin", "max_hold", "search_parameters"}
HYPERPARAMETER_KEYS = {
    "tabular": TABULAR_KEYS, "dqn": DQN_KEYS, "double_dqn": DQN_KEYS,
    "tabular_v2": TABULAR_V2_KEYS, "dqn_v2": DQN_V2_KEYS, "double_dqn_v2": DQN_V2_KEYS,
    "es_v2": ES_V2_KEYS,
}


def default_learners() -> tuple[dict, ...]:
    """Original-default hyperparameters; the pilot config replaces these."""
    return (
        {"name": "tabular", "algorithm": "tabular", "hyperparameters": {}},
        {"name": "dqn", "algorithm": "dqn", "hyperparameters": {}},
        {"name": "double_dqn", "algorithm": "double_dqn", "hyperparameters": {}},
    )


@dataclass(frozen=True)
class M2Config:
    training_seeds: tuple[int, ...] = (10000, 10001, 10002)
    validation_seeds: tuple[int, ...] = (9000, 9001, 9002, 9003, 9004)
    evaluation_seeds: tuple[int, ...] = (20000, 20001, 20002, 20003, 20004)
    # Small-map training/evaluation loads and proposal-map transfer loads (name, tasks/tick).
    loads: tuple[tuple[str, float], ...] = (("light", 0.1), ("heavy", 0.3))
    transfer_maps: tuple[str, ...] = MAPS
    transfer_loads: tuple[tuple[str, float], ...] = (("light", 0.005), ("heavy", 0.05))
    fleet_size: int = 4
    candidate_count: int = 3
    warmup_steps: int = 100
    measurement_steps: int = 600
    planner: str = "whca_star"
    window_size: int = 8
    condition: str = "hmm_risk"
    risk_model_path: str | None = "results/hmm_segment_learning_m1_c3/learned_model.json"
    missing_probability: float = 0.1
    delay_probability: float = 0.2
    policy_risk_weight: float = 5.0
    risk_weight: float = 0.3
    risk_wait_penalty: float = 1.3
    episodes: int = 1000
    validation_every: int = 50
    learners: tuple[dict, ...] = default_learners()
    run_timeout_seconds: float = 1800
    planning_timeout_seconds: float = 5
    episode_timeout_seconds: float = 120
    budget_seconds: float = 7200
    transition: tuple = HMMModel().transition
    emission: tuple = HMMModel().emission
    initial: tuple = HMMModel().initial

    def __post_init__(self):
        for field in ("training_seeds", "validation_seeds", "evaluation_seeds", "transfer_maps"):
            values = tuple(getattr(self, field))
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{field} must be nonempty and unique")
            object.__setattr__(self, field, values)
        for field in ("training_seeds", "validation_seeds", "evaluation_seeds"):
            for value in getattr(self, field):
                self._integer(value, field, 0)
        groups = [set(self.training_seeds), set(self.validation_seeds), set(self.evaluation_seeds)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("training, validation and evaluation seeds must be disjoint")
        for field in ("loads", "transfer_loads"):
            pairs = tuple((str(name), float(rate)) for name, rate in getattr(self, field))
            names = [name for name, _ in pairs]
            if not pairs or len(set(names)) != len(names):
                raise ValueError(f"{field} must be nonempty with unique names")
            if any(not isfinite(rate) or rate <= 0 for _, rate in pairs):
                raise ValueError(f"{field} rates must be finite and positive")
            object.__setattr__(self, field, pairs)
        if set(self.transfer_maps) - set(MAPS):
            raise ValueError("unknown proposal map")
        if self.condition not in ("hmm_risk", "no_risk"):
            raise ValueError("M2 training cannot use oracle hidden-state inputs")
        for field in ("fleet_size", "candidate_count", "measurement_steps", "window_size",
                      "episodes", "validation_every"):
            self._integer(getattr(self, field), field, 1)
        self._integer(self.warmup_steps, "warmup_steps", 0)
        if self.validation_every > self.episodes:
            raise ValueError("validation_every cannot exceed episodes")
        for field in ("run_timeout_seconds", "planning_timeout_seconds",
                      "episode_timeout_seconds", "budget_seconds"):
            value = getattr(self, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        learners = tuple(self._learner(spec) for spec in self.learners)
        names = [spec["name"] for spec in learners]
        if not learners or len(set(names)) != len(names):
            raise ValueError("learners must be nonempty with unique names")
        object.__setattr__(self, "learners", learners)
        model = HMMModel(transition=self.transition, emission=self.emission, initial=self.initial)
        for field in ("transition", "emission", "initial"):
            object.__setattr__(self, field, getattr(model, field))
        # Fail early if any derived episode would be invalid.
        self.episode_config("small", self.loads[0][1], self.validation_seeds[0])

    @staticmethod
    def _integer(value, name, minimum):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    @staticmethod
    def _learner(spec) -> dict:
        spec = dict(spec)
        if set(spec) != {"name", "algorithm", "hyperparameters"}:
            raise ValueError("learner specs need exactly name, algorithm and hyperparameters")
        if spec["algorithm"] not in ALGORITHMS:
            raise ValueError(f"unknown learner algorithm {spec['algorithm']!r}")
        allowed = HYPERPARAMETER_KEYS[spec["algorithm"]]
        unknown = set(spec["hyperparameters"]) - allowed
        if unknown:
            raise ValueError(f"unknown {spec['algorithm']} hyperparameters: {sorted(unknown)}")
        if not str(spec["name"]).replace("_", "").isalnum():
            raise ValueError("learner names must be alphanumeric/underscore")
        return {"name": str(spec["name"]), "algorithm": spec["algorithm"],
                "hyperparameters": dict(spec["hyperparameters"])}

    @property
    def horizon(self) -> int:
        return self.warmup_steps + self.measurement_steps

    def episode_config(self, map_name: str, arrival_rate: float, seed: int, **overrides) -> EpisodeConfig:
        """One fixed-horizon episode with the shared simulator settings."""
        base = EpisodeConfig(
            map_name=map_name, fleet_size=self.fleet_size, arrival_rate=arrival_rate,
            warmup_steps=self.warmup_steps, measurement_steps=self.measurement_steps,
            drain_steps=0, max_steps=self.horizon, candidate_count=self.candidate_count,
            seed=seed, policy="nearest", policy_risk_weight=self.policy_risk_weight,
            planner=self.planner, window_size=self.window_size, condition=self.condition,
            risk_model_path=self.risk_model_path, missing_probability=self.missing_probability,
            delay_probability=self.delay_probability, risk_weight=self.risk_weight,
            risk_wait_penalty=self.risk_wait_penalty,
            planning_timeout_seconds=self.planning_timeout_seconds,
            episode_timeout_seconds=self.episode_timeout_seconds,
            transition=self.transition, emission=self.emission, initial=self.initial,
        )
        return replace(base, **overrides)

    def training_episode_seed(self, training_seed: int, episode: int) -> int:
        """Derived 64-bit episode seed; never equals a validation/evaluation seed."""
        seed = derive_seed(training_seed, f"m2-train-episode-{episode}")
        if seed in self.validation_seeds or seed in self.evaluation_seeds:
            raise ValueError("derived training seed collides with a reserved seed")
        return seed

    def training_load(self, episode: int) -> tuple[str, float]:
        """Loads alternate so every learner sees the same balanced schedule."""
        return self.loads[episode % len(self.loads)]

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    def inputs(self, root: Path = ROOT):
        paths = [root / self.risk_model_path] if self.risk_model_path else []
        for name in self.transfer_maps:
            paths.extend(self.episode_config(name, self.transfer_loads[0][1], self.evaluation_seeds[0])
                         .inputs(root))
        return sorted(set(paths))


def smoke_config() -> M2Config:
    """Tiny end-to-end check. Its 'evaluation' seed is a validation seed (9001), so
    smoke runs and tests never touch the reserved held-out seeds."""
    return M2Config(
        training_seeds=(10000,), validation_seeds=(9000,), evaluation_seeds=(9001,),
        loads=(("light", 0.2),), transfer_maps=(MAPS[0],), transfer_loads=(("light", 0.05),),
        fleet_size=2, warmup_steps=2, measurement_steps=10, episodes=2, validation_every=1,
        learners=(
            {"name": "tabular", "algorithm": "tabular", "hyperparameters": {}},
            {"name": "dqn", "algorithm": "dqn",
             "hyperparameters": {"hidden_size": 8, "batch_size": 4, "replay_capacity": 64}},
        ),
        run_timeout_seconds=20, planning_timeout_seconds=2, episode_timeout_seconds=10,
        budget_seconds=25,
    )
