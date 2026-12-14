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
    parser.add_argument("name", choices=(*PROFILES, "m1", "m2", "m3", "e9"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path, help="JSON M1Config/M2Config/M3Config for m1/m2/m3 "
                        "(an EpisodeConfig list for m2 --stage evaluate); list of EpisodeConfig "
                        "objects otherwise")
    parser.add_argument("--stage", choices=("train", "eval-config", "evaluate", "report"),
                        default="train", help="m2 stages; m3 accepts report (with --output)")
    parser.add_argument("--training-output", type=Path, help="m2: finished training directory")
    parser.add_argument("--evaluation-output", type=Path, help="m2 report: evaluation directory")
    parser.add_argument("--write", type=Path, help="m2 eval-config: destination JSON")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--purpose", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--budget-seconds", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--kind", choices=("primary", "secondary"), default="primary",
                        help="e9 report/grid family")
    parser.add_argument("--workers", type=int, default=1,
                        help="m2 train/evaluate: parallel processes (runs or cases)")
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
    if args.name == "m2":
        _m2(args, parser, purpose, output)
        return
    if args.name == "m3":
        _m3(args, parser, purpose, output)
        return
    if args.name == "e9":
        _e9(args, parser, purpose, output)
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


def _m2(args, parser, purpose: str, output: Path) -> None:
    """Training, evaluation-config generation, held-out evaluation and reporting."""
    from mapf_warehouse.experiments.m2_config import M2Config, smoke_config
    from mapf_warehouse.experiments.m2_eval import (
        run_evaluation,
        write_evaluation_config,
    )
    from mapf_warehouse.experiments.m2_report import summarize_m2
    from mapf_warehouse.experiments.m2_train import run_training

    def m2_config():
        config = (smoke_config() if args.smoke else
                  M2Config(**json.loads(args.config.read_text())) if args.config else M2Config())
        if args.budget_seconds is not None:
            config = replace(config, budget_seconds=min(config.budget_seconds, args.budget_seconds))
        return config

    if args.stage == "train":
        manifest = run_training(m2_config(), output, purpose=purpose, resume=args.resume,
                                workers=args.workers)
        summarize_m2(output, plots=args.plot)
        print(output)
        if any(run["status"] != "complete" for run in manifest["runs"]):
            raise SystemExit(1)
    elif args.stage == "eval-config":
        if not (args.training_output and args.write):
            parser.error("eval-config needs --config/--smoke, --training-output and --write")
        count = write_evaluation_config(m2_config(), args.training_output, args.write)
        print(f"{count} cases -> {args.write}")
    elif args.stage == "evaluate":
        if not args.config:
            parser.error("evaluate needs --config with an EpisodeConfig list")
        cases = [EpisodeConfig(**row) for row in json.loads(args.config.read_text())]
        budget = args.budget_seconds if args.budget_seconds is not None else 5400
        manifest = run_evaluation(cases, output, purpose=purpose, budget_seconds=budget,
                                  resume=args.resume, workers=args.workers)
        print(output)
        if any(c["status"] not in ("complete", "horizon_reached") for c in manifest["cases"]):
            raise SystemExit(1)
    else:
        if not args.training_output:
            parser.error("report needs --training-output")
        print(summarize_m2(args.training_output, args.evaluation_output, plots=True))


def _m3(args, parser, purpose: str, output: Path) -> None:
    """Run E6–E8 (or only regenerate the report of an existing study)."""
    from mapf_warehouse.experiments.m3_config import M3Config, smoke_config
    from mapf_warehouse.experiments.m3_report import summarize_m3
    from mapf_warehouse.experiments.m3_study import run_study

    if args.stage == "report":
        if not args.output:
            parser.error("m3 --stage report needs the --output of an existing study")
        print(summarize_m3(output, plots=True))
        return
    config = (smoke_config() if args.smoke else
              M3Config(**json.loads(args.config.read_text())) if args.config else M3Config())
    # The cap is a runner setting: it never changes the configuration checked by
    # final mode, and an explicit larger cap can finish jobs left not_run_budget.
    manifest = run_study(config, output, purpose=purpose, resume=args.resume,
                         budget_seconds=args.budget_seconds)
    summarize_m3(output, plots=args.plot)
    print(output)
    # Caps, cycles and planning timeouts are routing outcomes; runner failures are not.
    if any(job["status"] in ("error", "budget_timeout", "not_run_budget", "interrupted")
           for job in manifest["jobs"]):
        raise SystemExit(1)


def _e9(args, parser, purpose: str, output: Path) -> None:
    """E9 uses the shared frozen-grid runner and an archive-safe system report."""
    from mapf_warehouse.experiments.system_report import summarize_system
    from mapf_warehouse.experiments.system_study import smoke_configs

    if args.stage == "report":
        if not args.output:
            parser.error("e9 report needs --output")
        print(summarize_system(output, kind=args.kind))
        return
    if not args.smoke and not args.config:
        parser.error("e9 needs --config or --smoke")
    configs = (smoke_configs() if args.smoke else
               [EpisodeConfig(**r) for r in json.loads(args.config.read_text())])
    budget = args.budget_seconds if args.budget_seconds is not None else (
        7200 if args.kind == "primary" else 1800)
    manifest = run_batch(configs, output, purpose=purpose, budget_seconds=budget,
                         resume=args.resume)
    summarize_system(output, kind=args.kind, plots=args.plot)
    print(output)
    if any(c["status"] not in ("complete", "horizon_reached") for c in manifest["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
