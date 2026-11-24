"""E4/E5 tables and figures from frozen M2 training and evaluation outputs.

Learned-policy outcomes are averaged over training seeds within each held-out
evaluation seed before paired comparison with nearest-greedy, so the unit of
inference is the evaluation seed. Incomplete training-repeat groups invalidate
their seed mean; inferential comparisons require all planned evaluation seeds.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mapf_warehouse.experiments.plotting import STYLE, plot_paired_differences
from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import atomic_json, batch_results, write_csv

POLICY_ORDER = ("nearest", "risk_aware", "tabular", "dqn", "double_dqn")
LABELS = {"nearest": "Nearest greedy", "risk_aware": "Risk-aware greedy",
          "tabular": "Tabular Q", "dqn": "DQN", "double_dqn": "Double DQN"}
COLORS = {"nearest": "#555555", "risk_aware": "#8c6d31", "tabular": "#2364aa",
          "dqn": "#c0392b", "double_dqn": "#1e8449"}
METRICS = (
    ("throughput_per_tick", "Throughput (tasks / tick)"),
    ("measurement_backlog_area", "Backlog area (task-ticks)"),
    ("mean_service_time_completed", "Mean service time, completed tasks (ticks)"),
)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists() or not path.stat().st_size:
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def learning_curves(training_output: Path) -> list[dict]:
    manifest = json.loads((training_output / "manifest.json").read_text())
    rows = []
    for run in manifest["runs"]:
        if not run["attempts"]:
            continue
        directory = training_output / run["attempts"][-1]["directory"]
        for row in _read_csv(directory / "validation.csv"):
            rows.append({"learner": run["learner"], "algorithm": run["algorithm"],
                         "training_seed": run["training_seed"], "status": run["status"],
                         **{k: (float(v) if v not in ("", None) else None) for k, v in row.items()}})
    return rows


def plot_learning_curves(training_output: Path, output: Path) -> None:
    manifest = json.loads((training_output / "manifest.json").read_text())
    rows = learning_curves(training_output)
    by_learner = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        by_learner[row["learner"]][int(row["episode"])][row["training_seed"]] = row
    algorithms = [s["algorithm"] for s in manifest["config"]["learners"]]
    shared = {a for a in algorithms if algorithms.count(a) > 1}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
        for learner, by_episode in by_learner.items():
            algorithm = next(s["algorithm"] for s in manifest["config"]["learners"]
                             if s["name"] == learner)
            episodes = sorted(by_episode)
            seeds = len(manifest["config"]["training_seeds"])
            for axis, key in zip(axes, ("validation_mean_reward", "wait_rate_when_assignable"),
                                 strict=True):
                values = [[by_episode[e][s][key] for s in manifest["config"]["training_seeds"]]
                          if all(s in by_episode[e] and by_episode[e][s][key] is not None
                                 for s in manifest["config"]["training_seeds"]) else []
                          for e in episodes]
                keep = [i for i, v in enumerate(values) if v]
                x = [episodes[i] for i in keep]
                mean = [float(np.mean(values[i])) for i in keep]
                low = [float(np.min(values[i])) for i in keep]
                high = [float(np.max(values[i])) for i in keep]
                # Pilot variants share an algorithm; give them distinct cycle colours.
                color = None if algorithm in shared else COLORS.get(algorithm)
                if color is None:
                    color = f"C{list(by_learner).index(learner) % 10}"
                axis.plot(x, mean, color=color, label=f"{LABELS.get(algorithm, learner)} "
                          f"(mean of {seeds} seeds)" if learner == algorithm else learner)
                axis.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
        for name, style in (("nearest", "--"), ("risk_aware", ":")):
            value = manifest["baseline_validation_mean_reward"][name]
            if value is None:
                continue
            axes[0].axhline(value, color=COLORS[name], linestyle=style, linewidth=1,
                            label=LABELS[name])
        axes[0].set_xlabel("Training episodes")
        axes[0].set_ylabel("Validation mean reward (higher is better)")
        axes[1].set_xlabel("Training episodes")
        axes[1].set_ylabel("Wait rate when an assignment was possible")
        axes[1].set_ylim(-0.02, 1.02)
        axes[0].legend(fontsize=7, frameon=False)
        fig.suptitle("Shaded bands span the minimum to maximum across training seeds", fontsize=8)
        fig.tight_layout()
        _save(fig, output)


def _case_key(config: dict) -> tuple:
    return (config["map_name"], config["arrival_rate"], config["seed"])


def _parse(value: str | None):
    """CSV text back to None, bool, int, float or the original string."""
    if value in ("", None):
        return None
    if value in ("True", "False"):
        return value == "True"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def episode_results(evaluation_output: Path) -> list[dict]:
    """Per-case config and metrics from ``episodes.csv`` (committed, unlike case logs).

    Falls back to per-case result files only when the CSV is absent.
    """
    path = evaluation_output / "episodes.csv"
    if not path.exists():
        manifest = json.loads((evaluation_output / "manifest.json").read_text())
        return batch_results(evaluation_output, manifest)
    rows = []
    for row in _read_csv(path):
        parsed = {key: _parse(value) for key, value in row.items()}
        config = {"map_name": row["map_name"], "arrival_rate": float(row["arrival_rate"]),
                  "seed": int(row["seed"]), "policy": row["policy"],
                  "policy_checkpoint": row["policy_checkpoint"] or None}
        rows.append({"config": config, "metrics": parsed})
    return rows


def evaluation_tables(evaluation_output: Path, training_output: Path) -> dict:
    """Require every training repeat before forming an evaluation-seed mean."""
    training = json.loads((training_output / "manifest.json").read_text())
    evaluation = json.loads((evaluation_output / "manifest.json").read_text())
    owner = {run["selected_checkpoint"]: run for run in training["runs"]
             if run.get("selected_checkpoint")}
    expected = {name: {"baseline"} for name in ("nearest", "risk_aware")}
    for spec in training["config"]["learners"]:
        expected.setdefault(spec["algorithm"], set())
        for seed in training["config"]["training_seeds"]:
            run = next((r for r in training["runs"] if r["learner"] == spec["name"]
                        and r["training_seed"] == seed), {})
            expected[spec["algorithm"]].add(run.get("selected_checkpoint") or
                                           f"missing:{spec['name']}:{seed}")
    planned = defaultdict(set)
    for case in evaluation["cases"]:
        c = case["config"]
        planned[(c["map_name"], c["arrival_rate"])].add(c["seed"])
    members = defaultdict(dict)
    incomplete, episodes = [], []
    for result in episode_results(evaluation_output):
        config, metrics = result["config"], result["metrics"]
        policy, checkpoint = config["policy"], config["policy_checkpoint"]
        run = owner.get(checkpoint) if checkpoint else None
        if checkpoint and run is None:
            raise ValueError(f"evaluation checkpoint is absent from training manifest: {checkpoint}")
        row = {"map": config["map_name"], "arrival_rate": config["arrival_rate"],
               "evaluation_seed": config["seed"], "policy": policy,
               "training_seed": run["training_seed"] if run else None,
               **metrics}
        episodes.append(row)
        if not metrics.get("measurement_complete"):
            incomplete.append(row)
            continue
        for metric, _ in METRICS:
            value = metrics.get(metric)
            if value is not None and np.isfinite(value):
                key = (metric, config["map_name"], config["arrival_rate"], policy, config["seed"])
                part = checkpoint or "baseline"
                if part in members[key]:
                    raise ValueError("duplicate evaluation member in seed group")
                members[key][part] = float(value)
    averaged, summary, missing_groups = {}, [], []
    for metric, _ in METRICS:
        for (map_name, rate), seeds in sorted(planned.items()):
            for policy, parts in expected.items():
                valid = {}
                for seed in sorted(seeds):
                    values = members[(metric, map_name, rate, policy, seed)]
                    if set(values) != parts:
                        missing_groups.append({"metric": metric, "map": map_name, "arrival_rate": rate,
                                               "policy": policy, "evaluation_seed": seed,
                                               "missing_members": sorted(parts - set(values)),
                                               "reason": "missing, incomplete or undefined metric"})
                    else:
                        valid[seed] = float(np.mean(list(values.values())))
                averaged[(metric, map_name, rate, policy)] = valid
                summary.append({"metric": metric, "map": map_name, "arrival_rate": rate,
                                "policy": policy, "planned_seeds": len(seeds), "n_seeds": len(valid),
                                "training_members_per_seed": len(parts),
                                "status": "complete" if len(valid) == len(seeds) else "incomplete_groups",
                                "mean": float(np.mean(list(valid.values()))) if valid else None,
                                "sd": float(np.std(list(valid.values()), ddof=1)) if len(valid) > 1 else None})
    comparisons = []
    for (metric, map_name, rate, policy), by_seed in averaged.items():
        seeds = planned[(map_name, rate)]
        for reference_policy in ("nearest", "risk_aware"):
            if policy == reference_policy or (policy == "nearest" and reference_policy == "risk_aware"):
                continue
            reference = averaged[(metric, map_name, rate, reference_policy)]
            shared = set(reference) & set(by_seed)
            missing = sorted(seeds - shared)
            row = {"metric": metric, "map": map_name, "arrival_rate": rate,
                   "treatment": policy, "reference": reference_policy, "planned_seeds": len(seeds),
                   "dropped_seeds": missing, "status": "incomplete_pairs" if missing else "complete",
                   "n_pairs": len(shared)}
            # No inferential comparison of selectively retained task/training seeds.
            if not missing:
                row.update(paired_summary(reference, by_seed))
            comparisons.append(row)
    return {"episodes": episodes, "summary": summary, "comparisons": comparisons,
            "incomplete": incomplete, "missing_groups": missing_groups}


def plot_policy_comparison(tables: dict, output: Path) -> None:
    for metric, label in METRICS:
        for reference in ("nearest", "risk_aware"):
            rows = [r for r in tables["comparisons"] if r["metric"] == metric
                    and r["reference"] == reference and r["status"] == "complete"]
            if not rows:
                continue
            ordered = sorted(rows, key=lambda r: (r["map"], r["arrival_rate"],
                                                  POLICY_ORDER.index(r["treatment"])))
            summaries = {
                f"{r['map'].replace('warehouse-10-20-10-', 'wh-')} λ={r['arrival_rate']:g}: "
                f"{LABELS[r['treatment']]}": r for r in ordered
            }
            plot_paired_differences(summaries, output.with_name(f"{output.name}_{reference}_{metric}"),
                                    metric=f"{label}, minus {LABELS[reference]}")


def diagnostics_table(evaluation_output: Path) -> list[dict]:
    rows = _read_csv(evaluation_output / "decision_diagnostics.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], float(row["arrival_rate"]))].append(row)
    table = []
    for (policy, rate), members in sorted(grouped.items()):
        table.append({"policy": policy, "arrival_rate": rate, "episodes": len(members),
                      "complete_episodes": sum(r.get("status") == "complete" for r in members),
                      **{key: _mean_field([r for r in members if r.get("status") == "complete"], key)
                         for key in ("wait_rate_when_assignable", "agreement_with_nearest",
                                     "table_coverage")}})
    return table


def changes_from_original(spec: dict) -> int:
    """How many hyperparameters differ from the learner class's own defaults."""
    import inspect

    from mapf_warehouse.assignment.dqn import DQNAgent
    from mapf_warehouse.assignment.q_learning import TabularQLearning
    cls = TabularQLearning if spec["algorithm"] == "tabular" else DQNAgent
    defaults = {name: p.default for name, p in inspect.signature(cls.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}
    return sum(defaults.get(key, object()) != value for key, value in spec["hyperparameters"].items())


def select_configurations(manifest: dict, tolerance: float = 0.01) -> list[dict]:
    """Apply the declared pilot rule to every algorithm in a pilot manifest.

    Keep the configuration whose best validation checkpoint scores highest. Scores
    within ``tolerance`` (relative) of the best tie; ties go to the configuration
    with fewer changes from the original defaults, then to the higher score.
    Runs without a validation checkpoint cannot be selected.
    """
    specs = {spec["name"]: spec for spec in manifest["config"]["learners"]}
    by_algorithm = defaultdict(list)
    for run in manifest["runs"]:
        if run.get("selected_validation_mean_reward") is not None:
            by_algorithm[run["algorithm"]].append(run)
    rows = []
    for algorithm in sorted(by_algorithm):
        runs = by_algorithm[algorithm]
        best = max(run["selected_validation_mean_reward"] for run in runs)
        tied = [run for run in runs
                if run["selected_validation_mean_reward"] >= best - tolerance * abs(best)]
        tied.sort(key=lambda run: (changes_from_original(specs[run["learner"]]),
                                   -run["selected_validation_mean_reward"]))
        winner = tied[0]
        rows.append({"algorithm": algorithm, "selected": winner["learner"],
                     "selected_validation_mean_reward": winner["selected_validation_mean_reward"],
                     "best_validation_mean_reward": best,
                     "tied": sorted(run["learner"] for run in tied),
                     "hyperparameters": specs[winner["learner"]]["hyperparameters"]})
    return rows


def _mean_field(rows: list[dict], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) not in ("", None)]
    return float(np.mean(values)) if values else None


def summarize_m2(training_output: Path, evaluation_output: Path | None = None, *,
                 plots: bool = True) -> dict:
    report = training_output / "report"
    report.mkdir(parents=True, exist_ok=True)
    curves = learning_curves(training_output)
    write_csv(report / "learning_curves.csv", curves)
    result = {"learning_curve_points": len(curves)}
    if plots and curves:
        plot_learning_curves(training_output, report / "fig_m2_learning_curves")
    if evaluation_output is not None:
        tables = evaluation_tables(evaluation_output, training_output)
        destination = evaluation_output / "report"
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("episodes", "summary", "comparisons", "incomplete", "missing_groups"):
            write_csv(destination / f"{name}.csv", tables[name])
        diagnostics = diagnostics_table(evaluation_output)
        write_csv(destination / "decision_summary.csv", diagnostics)
        atomic_json(destination / "comparisons.json", tables["comparisons"])
        if plots:
            plot_policy_comparison(tables, destination / "fig_m2_policy_difference")
        result.update({"comparisons": len(tables["comparisons"]),
                       "incomplete_cases": len(tables["incomplete"]),
                       "incomplete_seed_groups": len(tables["missing_groups"])})
    return result


__all__ = ["evaluation_tables", "learning_curves", "select_configurations", "summarize_m2"]
