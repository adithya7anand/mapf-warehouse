"""Drop-14 validation pilot: v2 learners against greedy on fresh validation seeds.

Small map only; never the held-out evaluation seeds. ``--write`` turns a
finished pilot training stage (``m2 --stage train``) into an episode list:
nearest and risk-aware greedy, the prior-only control and every selected v2
checkpoint, on the protocol's ``post_hoc_seed_splits.validation_check`` seeds
at the light, near-capacity and heavy small-map loads. ``m2 --stage evaluate``
runs that list; ``--summarize`` then writes each policy's paired difference
from risk-aware greedy (mean, wins/ties/losses, and a seeded paired bootstrap
95% interval) to ``pilot_summary.csv`` next to the evaluation's
``episodes.csv``. Higher total reward is better (reward = minus unfinished
tasks per tick).
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import BASELINES, V2_ALGORITHMS, M2Config
from mapf_warehouse.experiments.m2_eval import trained_policies
from mapf_warehouse.experiments.storage import write_csv

REFERENCE = "risk_aware"
LIGHT, HEAVY = 0.08, 0.22
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 14


def check_seeds(root: Path = ROOT) -> tuple[int, ...]:
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    return tuple(protocol["post_hoc_seed_splits"]["validation_check"])


def near_capacity_rate(selection: Path) -> float:
    """The small map's near-capacity rate chosen by the capacity pilot."""
    return float(json.loads(selection.read_text())["small"]["near_capacity_arrival_rate"])


def pilot_cases(trainings: list[tuple[M2Config, dict]], *, seeds: tuple[int, ...],
                loads: tuple[tuple[str, float], ...]) -> list[EpisodeConfig]:
    """Every baseline, the control and each selected checkpoint on every seed and load.

    ``trainings`` pairs each pilot training configuration with its manifest; the
    configurations must share the simulator settings (only the learners differ).
    """
    first = trainings[0][0]
    policies = [{"policy": name} for name in (*BASELINES, "prior_only")]
    for config, manifest in trainings:
        if manifest["config"] != config.to_dict():
            raise ValueError("training manifest was produced by a different M2 configuration")
        if config.episode_config("small", 0.1, 0) != first.episode_config("small", 0.1, 0):
            raise ValueError("pilot trainings must share the simulator settings")
        available, missing = trained_policies(manifest)
        if missing:
            raise ValueError(f"pilot training runs without a selected checkpoint: {missing}")
        for run in available:
            policy = {"policy": run["algorithm"], "policy_checkpoint": run["checkpoint"]}
            if run["algorithm"] not in V2_ALGORITHMS:
                policy["policy_hidden_size"] = run["hidden_size"]
            policies.append(policy)
    return [first.episode_config("small", rate, seed, **policy)
            for _name, rate in loads for seed in seeds for policy in policies]


def _label(row: dict) -> str:
    checkpoint = row.get("policy_checkpoint") or ""
    if not checkpoint:
        return row["policy"]
    run = Path(checkpoint).parts[-3] if len(Path(checkpoint).parts) >= 3 else checkpoint
    return f"{row['policy']}[{run}]"


def paired_bootstrap(differences: list[float], *, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile 95% interval of the mean paired difference."""
    values = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_pilot(evaluation_output: Path, metric: str = "total_reward") -> list[dict]:
    """Paired differences from risk-aware greedy per load and policy (same seeds)."""
    with (evaluation_output / "episodes.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["status"] in ("complete", "horizon_reached")]
    reference = {(float(r["arrival_rate"]), int(r["seed"])): float(r[metric])
                 for r in rows if r["policy"] == REFERENCE}
    groups: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(float(row["arrival_rate"]), _label(row))].append(row)
    summary = []
    for (rate, label), members in sorted(groups.items()):
        paired = [(float(r[metric]), reference[(rate, int(r["seed"]))]) for r in members
                  if (rate, int(r["seed"])) in reference]
        differences = [value - base for value, base in paired]
        low, high = paired_bootstrap(differences) if differences else (None, None)
        summary.append({
            "arrival_rate": rate, "policy": label, "episodes": len(members),
            "paired_episodes": len(differences),
            f"mean_{metric}": statistics.fmean(float(r[metric]) for r in members),
            f"mean_{metric}_risk_aware": statistics.fmean(base for _, base in paired)
            if paired else None,
            "mean_difference": statistics.fmean(differences) if differences else None,
            "ci95_low": low, "ci95_high": high,
            "wins": sum(d > 0 for d in differences), "ties": sum(d == 0 for d in differences),
            "losses": sum(d < 0 for d in differences),
        })
    write_csv(evaluation_output / "pilot_summary.csv", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, nargs="+",
                        help="M2Config JSON of each pilot training")
    parser.add_argument("--training-output", type=Path, nargs="+",
                        help="output directory of each pilot training, in --config order")
    parser.add_argument("--selection", type=Path,
                        default=ROOT / "results/paper/m2/capacity-pilot-v2/selection.json")
    parser.add_argument("--write", type=Path, help="episode list to write")
    parser.add_argument("--summarize", type=Path, help="finished evaluation output directory")
    args = parser.parse_args()
    if args.write:
        if not (args.config and args.training_output
                and len(args.config) == len(args.training_output)):
            parser.error("--write needs one --config per --training-output")
        trainings = [(M2Config(**json.loads(config.read_text())),
                      json.loads((output / "manifest.json").read_text()))
                     for config, output in zip(args.config, args.training_output, strict=True)]
        loads = (("light", LIGHT), ("near_capacity", near_capacity_rate(args.selection)),
                 ("heavy", HEAVY))
        cases = pilot_cases(trainings, seeds=check_seeds(), loads=loads)
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps([c.to_dict() for c in cases], indent=2) + "\n")
        print(f"{len(cases)} cases -> {args.write}")
    if args.summarize:
        for row in summarize_pilot(args.summarize):
            print(f"{row['arrival_rate']:.3f} {row['policy']:45s} "
                  f"diff={row['mean_difference']:+9.1f} "
                  f"CI=[{row['ci95_low']:+.1f}, {row['ci95_high']:+.1f}] "
                  f"W/T/L={row['wins']}/{row['ties']}/{row['losses']}")


if __name__ == "__main__":
    main()
