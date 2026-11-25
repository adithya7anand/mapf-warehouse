"""Paper-sized figures drawn only from frozen report CSVs; nothing is simulated.

Each study report already holds the plotted values: E1 means, E4 learning
curves, E7 static outcomes and E9 paired seed-level differences. This script
only selects them and lays them out at AAAI text width with legible fonts.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mapf_warehouse.experiments.plotting import STYLE

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
CONTRASTS = (("no_risk", "hmm_risk", "HMM risk − no risk", "#2364aa", "o"),
             ("hmm_risk", "oracle_system", "Oracle − HMM risk", "#c0392b", "s"))
METRICS = (("throughput_per_tick", "Throughput (tasks/100 ticks)", 100.0),
           ("measurement_backlog_area", "Backlog area (task-ticks)", 1.0),
           ("measurement_blocked_move_attempts", "Blocked entry attempts", 1.0),
           ("measurement_movement_delays", "Movement delays", 1.0))
MAP_LABELS = {"warehouse-10-20-10-2-1": "Map 1", "warehouse-10-20-10-2-2": "Map 2"}


def _save(fig, destination: Path, name: str) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / name
    for suffix in (".pdf", ".png"):
        # Drop the PDF creation date so a rebuild from the same CSVs is byte-stable.
        fig.savefig(target.with_suffix(suffix), bbox_inches="tight",
                    metadata={"CreationDate": None} if suffix == ".pdf" else None)
    plt.close(fig)
    return target.with_suffix(".pdf")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


ESTIMATORS = (("known_hmm", "Known-parameter HMM", "#2364aa", "o"),
              ("learned_hmm", "Learned HMM", "#e07a1f", "s"),
              ("last_observation", "Last observation", "#2a9d55", "^"),
              ("stationary", "Stationary prior", "#6c5b9e", "D"))


def e1_accuracy(m1: Path, destination: Path) -> Path:
    """Mean held-out E1 accuracy (five seeds) against missingness, one panel per noise."""
    rows = [r for r in _read_csv(m1 / "means.csv") if r["study"] == "E1"]
    noises = sorted({float(r["noise"]) for r in rows})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(noises), figsize=(7.0, 1.95), sharey=True)
        for axis, noise in zip(axes, noises, strict=True):
            for key, label, color, marker in ESTIMATORS:
                points = sorted((float(r["missing"]), float(r["accuracy"])) for r in rows
                                if float(r["noise"]) == noise and r["estimator"] == key)
                if any(r["usable_seeds"] != r["planned_seeds"] for r in rows
                       if float(r["noise"]) == noise and r["estimator"] == key):
                    raise ValueError("E1 paper figure requires every planned seed")
                axis.plot(*zip(*points, strict=True), color=color, marker=marker, markersize=3,
                          linewidth=1.1, label=label)
            axis.set_title(f"Emission noise {noise:g}", fontsize=8)
            axis.set_xticks([0, 0.25, 0.5, 0.75], ["0", ".25", ".5", ".75"])
            axis.tick_params(labelsize=7)
        axes[0].set_ylabel("Accuracy", fontsize=8)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4,
                   fontsize=7, frameon=False)
        fig.supxlabel("Probability that a report is missing", fontsize=8, y=0.0)
        fig.subplots_adjust(left=0.08, right=0.995, top=0.8, bottom=0.22, wspace=0.1)
        return _save(fig, destination, "fig_e1_accuracy_paper")


LEARNERS = (("tabular", "Tabular Q", "#2364aa"), ("dqn", "DQN", "#c0392b"),
            ("double_dqn", "Double DQN", "#2a9d55"))


def e4_learning(m2_training: Path, destination: Path) -> Path:
    """Mean over three training seeds with minimum-to-maximum bands, as in Drop 5."""
    rows = [r for r in _read_csv(m2_training / "report/learning_curves.csv")
            if r["status"] == "complete"]
    baselines = json.loads((m2_training / "manifest.json").read_text())[
        "baseline_validation_mean_reward"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.05))
        for key, label, color in LEARNERS:
            for axis, metric in zip(axes, ("validation_mean_reward", "wait_rate_when_assignable"),
                                    strict=True):
                by_episode = defaultdict(list)
                for row in rows:
                    if row["learner"] == key:
                        by_episode[float(row["episode"])].append(float(row[metric]))
                if {len(v) for v in by_episode.values()} != {3}:
                    raise ValueError("E4 paper figure requires all three training seeds")
                episodes = sorted(by_episode)
                values = np.array([by_episode[e] for e in episodes])
                axis.plot(episodes, values.mean(axis=1), color=color, linewidth=1.2,
                          label=f"{label} (mean of 3 seeds)")
                axis.fill_between(episodes, values.min(axis=1), values.max(axis=1), color=color,
                                  alpha=0.15, linewidth=0)
        axes[0].axhline(baselines["nearest"], color="#555555", linestyle="--", linewidth=1,
                        label="Nearest greedy")
        axes[0].axhline(baselines["risk_aware"], color="#8c6d46", linestyle=":", linewidth=1.2,
                        label="Risk-aware greedy")
        axes[0].set_ylabel("Validation reward", fontsize=8)
        axes[1].set_ylabel("Wait rate when assignable", fontsize=8)
        for axis in axes:
            axis.set_xlabel("Training episodes", fontsize=8)
            axis.tick_params(labelsize=7)
        axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
        fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.2, wspace=0.25)
        return _save(fig, destination, "fig_e4_learning_paper")


PLANNERS = (("whca_star", "WHCA*"), ("ecbs", "Windowed ECBS"), ("ecbs_full_trip", "Full-trip ECBS"))


def e7_static(m3_report: Path, destination: Path) -> Path:
    """Finished runs out of instances; the dashed line marks the end of the arrival bound."""
    rows = _read_csv(m3_report / "e7_static.csv")
    betas = sorted({float(r["risk_weight"]) for r in rows})
    etas = sorted({float(r["risk_wait_penalty"]) for r in rows})
    inside = [b for b in betas if all(r["lone_arrival_guaranteed_all"] == "True"
                                      for r in rows if float(r["risk_weight"]) == b)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(PLANNERS), figsize=(7.0, 1.75), sharey=True)
        for axis, (planner, title) in zip(axes, PLANNERS, strict=True):
            grid = np.full((len(etas), len(betas)), np.nan)
            cells = {(float(r["risk_wait_penalty"]), float(r["risk_weight"])): r
                     for r in rows if r["planner"] == planner}
            for i, eta in enumerate(etas):
                for j, beta in enumerate(betas):
                    row = cells.get((eta, beta))
                    if row is None:
                        axis.text(j, i, "n/a", ha="center", va="center", fontsize=7,
                                  color="#777777")
                        continue
                    grid[i, j] = int(row["complete"]) / int(row["instances"])
                    axis.text(j, i, f"{row['complete']}/{row['instances']}", ha="center",
                              va="center", fontsize=8,
                              color="white" if grid[i, j] > 0.6 else "black")
            axis.imshow(grid, cmap="Greens", vmin=0, vmax=1, origin="lower", aspect="auto")
            if inside and len(inside) < len(betas):
                axis.axvline(betas.index(max(inside)) + 0.5, color="#333333", linestyle="--",
                             linewidth=1)
            axis.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
            axis.set_yticks(range(len(etas)), [f"{e:g}" for e in etas])
            axis.set_xlabel(r"Risk weight $\beta$", fontsize=8)
            axis.tick_params(labelsize=7)
            axis.grid(False)
            axis.set_title(title, fontsize=8)
        axes[0].set_ylabel(r"Wait penalty $\eta_W$", fontsize=8)
        fig.subplots_adjust(left=0.08, right=0.995, top=0.88, bottom=0.25, wspace=0.08)
        return _save(fig, destination, "fig_e7_static_paper")


def read_pairs(report: Path) -> list[dict]:
    with (report / "paired.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["group"] = json.loads(row["group"])
        row["bootstrap_interval"] = (json.loads(row["bootstrap_interval"])
                                     if row["bootstrap_interval"] else None)
    return rows


def e9_primary(report: Path, destination: Path) -> Path:
    """Draw HMM − no-risk and oracle − HMM differences for outcome and congestion metrics."""
    rows = read_pairs(report)
    groups = sorted({(r["group"]["map_name"], r["group"]["arrival_rate"]) for r in rows})
    labels = [f"{MAP_LABELS.get(name, name)}, λ={rate:g}" for name, rate in groups]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(METRICS), figsize=(7.0, 2.4), sharey=True)
        for axis, (metric, title, scale) in zip(axes, METRICS, strict=True):
            axis.axvline(0, color="#555555", linewidth=0.8)
            for offset, (reference, treatment, label, color, marker) in zip(
                    (-0.16, 0.16), CONTRASTS, strict=True):
                for index, (name, rate) in enumerate(groups):
                    matches = [r for r in rows if r["metric"] == metric
                               and r["reference"] == reference and r["treatment"] == treatment
                               and r["group"]["map_name"] == name
                               and r["group"]["arrival_rate"] == rate]
                    if len(matches) != 1:
                        raise ValueError(f"expected one {metric} {reference}/{treatment} row")
                    row = matches[0]
                    if row["mean_difference"] == "":
                        continue
                    y = index + offset
                    center = float(row["mean_difference"]) * scale
                    axis.scatter([center], [y], color=color, marker=marker, s=16, zorder=3,
                                 label=label if index == 0 else None)
                    if row["bootstrap_interval"] is not None:
                        low, high = (float(v) * scale for v in row["bootstrap_interval"])
                        axis.hlines(y, low, high, color=color, linewidth=1.6)
                    if int(row["n_pairs"]) < int(row["expected_pairs"]):
                        axis.annotate(f"n={row['n_pairs']}", (center, y), xytext=(3, 2),
                                      textcoords="offset points", fontsize=6)
            axis.set_title(title, fontsize=8)
            axis.set_yticks(range(len(groups)), labels)
            axis.tick_params(labelsize=7)
        # The y-axis is shared: invert it once, or every panel's call flips it again.
        axes[0].invert_yaxis()
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.55, 1.04), ncol=2,
                   fontsize=7, frameon=False)
        fig.supxlabel("Paired difference over task seeds; bars are 95% bootstrap intervals",
                      fontsize=7, y=0.01)
        fig.subplots_adjust(left=0.13, right=0.99, top=0.83, bottom=0.2, wspace=0.14)
        return _save(fig, destination, "fig_e9_primary_paper")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1", type=Path, default=ROOT / "results/paper/m1/drop04-heldout")
    parser.add_argument("--m2-training", type=Path, default=ROOT / "results/paper/m2/train-v1")
    parser.add_argument("--m3-report", type=Path,
                        default=ROOT / "results/paper/m3/heldout-v1/report")
    parser.add_argument("--e9-report", type=Path,
                        default=ROOT / "results/paper/e9/primary-v1/report")
    parser.add_argument("--output", type=Path, default=PAPER / "figures")
    parser.add_argument("--only", choices=("e1", "e4", "e7", "e9"), action="append",
                        help="draw only these figures (default: all)")
    args = parser.parse_args()
    figures = {"e1": lambda: e1_accuracy(args.m1, args.output),
               "e4": lambda: e4_learning(args.m2_training, args.output),
               "e7": lambda: e7_static(args.m3_report, args.output),
               "e9": lambda: e9_primary(args.e9_report, args.output)}
    for name in args.only or figures:
        print(figures[name]())


if __name__ == "__main__":
    main()
