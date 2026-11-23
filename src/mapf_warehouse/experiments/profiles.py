"""Small harness profiles; scientific sweeps are frozen in later module drops."""

from dataclasses import replace

from mapf_warehouse.experiments.config import EpisodeConfig

PROFILES = {
    "system": ("condition", "no_risk", ("no_risk", "hmm_risk", "oracle_system")),
    "assignment": ("policy", "nearest", ("nearest", "risk_aware")),
    "routing": ("planner", "whca_star", ("whca_star", "ecbs")),
    "sensing": ("missing_probability", 0.1, (0.1, 0.5)),
}


def profile_configs(name: str, *, smoke: bool = False) -> list[EpisodeConfig]:
    dimension, _, values = PROFILES[name]
    base = EpisodeConfig(score_estimator=name == "sensing")
    if smoke:
        base = replace(base, fleet_size=2, measurement_steps=6, max_steps=6,
                       window_size=4, arrival_rate=0.5, episode_timeout_seconds=5,
                       planning_timeout_seconds=2)
    seeds = (9000,) if smoke else (9000, 9001)
    return [replace(base, seed=seed, **{dimension: value}) for seed in seeds for value in values]
