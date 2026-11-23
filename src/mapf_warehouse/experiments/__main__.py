"""python -m mapf_warehouse.experiments NAME [--smoke] [--config FILE]."""

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from mapf_warehouse.experiments.analysis import compare_results
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.profiles import PROFILES, profile_configs
from mapf_warehouse.experiments.storage import atomic_json, batch_results, run_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*PROFILES, "m1"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path, help="JSON M1Config object for m1; list of EpisodeConfig objects otherwise")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--purpose", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--budget-seconds", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.smoke and (args.config or args.purpose == "final"):
        parser.error("--smoke cannot be combined with a custom config or final purpose")
    if args.resume and not args.output:
        parser.error("--resume requires --output")
    if args.purpose == "final" and not args.config:
        parser.error("--purpose final requires a committed --config")
    purpose = "smoke" if args.smoke else args.purpose
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT / "results/paper" / args.name / f"{purpose}-{stamp}").resolve()
    if args.name == "m1":
        from mapf_warehouse.experiments.m1_config import M1Config, smoke_config
        from mapf_warehouse.experiments.m1_report import summarize_m1
        from mapf_warehouse.experiments.m1_study import run_study
        config = (smoke_config() if args.smoke else
                  M1Config(**json.loads(args.config.read_text())) if args.config else M1Config())
        if args.budget_seconds is not None:
            config = replace(config, budget_seconds=min(config.budget_seconds, args.budget_seconds))
        manifest = run_study(config, output, purpose=purpose, resume=args.resume)
        summarize_m1(output, plots=args.plot)
        print(output)
        if any(c["status"] != "complete" for c in manifest["jobs"]):
            raise SystemExit(1)
        return
    configs = ([EpisodeConfig(**row) for row in json.loads(args.config.read_text())]
               if args.config else profile_configs(args.name, smoke=args.smoke))
    budget = args.budget_seconds if args.budget_seconds is not None else 3600
    manifest = run_batch(configs, output, purpose=purpose,
                         budget_seconds=min(budget, 25) if args.smoke else budget,
                         resume=args.resume)
    dimension, reference, _ = PROFILES[args.name]
    comparisons = compare_results(batch_results(output, manifest), dimension=dimension, reference=reference)
    atomic_json(output / "comparisons.json", comparisons)
    if args.plot:
        from mapf_warehouse.experiments.plotting import plot_paired_differences
        valid = {f"{i + 1}. {r['treatment']} vs {r['reference']}": r
                 for i, r in enumerate(comparisons) if r["status"] == "ok"}
        if valid:
            plot_paired_differences(valid, output / "throughput", metric="Tasks / tick")
    print(output)
    if any(c["status"] in ("error", "episode_timeout", "planning_timeout", "budget_timeout",
                           "not_run_budget", "step_cap") for c in manifest["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
