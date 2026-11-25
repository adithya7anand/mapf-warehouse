"""E9 grids: matched primary conditions and a bounded heavy-load ablation."""

import json
from dataclasses import replace
from pathlib import Path

from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.profiles import profile_configs
from mapf_warehouse.experiments.storage import atomic_json

PRIMARY = ("no_risk", "hmm_risk", "oracle_system")


def system_configs(kind: str, seeds: tuple[int, ...], *, root: Path = ROOT) -> list[EpisodeConfig]:
    """Reuse the validation-calibrated Drop 3 grid; retain all three DQN seeds.

    Secondary comparisons hold HMM and heavy load fixed except for the explicitly
    named information ablations. These are transfer tests, not new training.
    """
    if kind not in ("primary", "secondary"):
        raise ValueError("unknown E9 grid")
    frozen = [EpisodeConfig(**r) for r in json.loads(
        (root / "configs/experiments/e9_system.json").read_text())]
    bases = {(c.map_name, c.arrival_rate): c for c in frozen if c.condition == "hmm_risk"}
    policies = []
    if kind == "secondary":
        manifest = json.loads((root / "results/paper/m2/train-v1/manifest.json").read_text())
        runs = [r for r in manifest["runs"] if r["algorithm"] == "dqn"]
        if (len(runs) != 3 or {r["training_seed"] for r in runs} != {10000, 10001, 10002}
                or any(r["status"] != "complete" or not r.get("selected_checkpoint") for r in runs)):
            raise ValueError("secondary E9 requires all three completed DQN training seeds")
        policies = [{"policy": "dqn", "policy_checkpoint": r["selected_checkpoint"],
                     "policy_hidden_size": r.get("hidden_size", 32)} for r in runs]
        for policy in policies:
            if not (root / policy["policy_checkpoint"]).is_file():
                raise ValueError("missing DQN checkpoint")
    cases = []
    # Balanced prefixes across maps/loads rather than exhausting one map first.
    for seed in seeds:
        for (_map, rate), base in sorted(bases.items()):
            if kind == "secondary" and rate != max(c.arrival_rate for c in frozen):
                continue
            variants = ([{"condition": condition} for condition in PRIMARY] if kind == "primary"
                        else [{}, {"planner": "ecbs"}, {"policy": "nearest"},
                              {"condition": "hmm_assignment"}, {"condition": "hmm_planner"},
                              {"condition": "oracle_planner"}, *policies])
            cases.extend(replace(base, seed=seed, **variant) for variant in variants)
    return cases


def smoke_configs() -> list[EpisodeConfig]:
    return profile_configs("system", smoke=True)


def write_grid(kind: str, seeds: tuple[int, ...], path: Path) -> int:
    cases = system_configs(kind, seeds)
    atomic_json(path, [c.to_dict() for c in cases])
    return len(cases)
