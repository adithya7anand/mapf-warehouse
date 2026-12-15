"""Paper-sized figures drawn from committed files at AAAI text width.

Study figures read frozen report CSVs only: E1 means, E4 learning curves, E5
comparisons, E7 static outcomes, E9 paired differences, the drop-14 M2
diagnostics, headroom and pilot summaries. The demo figures (maps, the M1
loop, the assignment decision and run snapshots) replay the committed
explainer run, seed 9000, with the committed simulator, because the stored
trace has no hidden congestion; each replayed frame is checked against the
stored trace first. The schematic of WHCA*'s reservation table reads no data.

    PYTHONPATH=src python paper/figures.py [--only NAME ...]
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
    """Mean held-out E1 accuracy and calibration error (five seeds) against missingness."""
    rows = [r for r in _read_csv(m1 / "means.csv") if r["study"] == "E1"]
    noises = sorted({float(r["noise"]) for r in rows})
    metrics = (("accuracy", "Accuracy"), ("ece", "Calibration error\n(ECE; lower is better)"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(noises), figsize=(7.0, 3.1), sharey="row", sharex=True)
        for column, noise in enumerate(noises):
            for row_index, (metric, label) in enumerate(metrics):
                axis = axes[row_index, column]
                for key, name, color, marker in ESTIMATORS:
                    selected = [r for r in rows if float(r["noise"]) == noise
                                and r["estimator"] == key]
                    if any(r["usable_seeds"] != r["planned_seeds"] for r in selected):
                        raise ValueError("E1 paper figure requires every planned seed")
                    points = sorted((float(r["missing"]), float(r[metric])) for r in selected)
                    axis.plot(*zip(*points, strict=True), color=color, marker=marker,
                              markersize=3, linewidth=1.1, label=name)
                if row_index == 0:
                    axis.set_title(f"Emission noise {noise:g}", fontsize=8)
                axis.set_xticks([0, 0.25, 0.5, 0.75], ["0", ".25", ".5", ".75"])
                axis.tick_params(labelsize=7)
                if column == 0:
                    axis.set_ylabel(label, fontsize=7.5)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4,
                   fontsize=7, frameon=False)
        fig.supxlabel("Probability that a report is missing", fontsize=8, y=0.0)
        fig.subplots_adjust(left=0.1, right=0.995, top=0.88, bottom=0.12, wspace=0.1,
                            hspace=0.12)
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


# --------------------------------------------------------------------------- drop-17 figures
# The demo figures replay the committed explainer run (seed 9000, a validation
# seed) with the committed simulator, because the stored trace has no hidden
# congestion. Each replay is checked against the stored trace before use.
STATE_COLORS = {"FREE": "#d4ecc9", "CONGESTED": "#f2a65a", "BLOCKED": "#9b2226"}
REPORT_COLORS = {"CLEAR": "#2a9d55", "BUSY": "#e07a1f", "STUCK": "#9b2226"}
OBSTACLE = "#3b3b3b"
DEMO_TRACE = ROOT / "docs/explainer/assets/demo-trace.js"


def demo_trace(path: Path = DEMO_TRACE) -> dict:
    trace = json.loads(path.read_text().split("=", 1)[1].strip().removesuffix(";"))
    return {**trace, "by_frame": {frame["t"]: frame for frame in trace["frames"]}}


def replay_demo(trace: dict) -> tuple[list[dict], dict]:
    """Rerun the demo episode and keep hidden states, reports and both risk grids per frame."""
    from mapf_warehouse.experiments.config import EpisodeConfig
    from mapf_warehouse.experiments.runner import build_environment, build_policy
    config = EpisodeConfig(**trace["config"], max_steps=trace["config"]["measurement_steps"])
    environment, simulation, _ = build_environment(config)
    policy = build_policy(config)
    warehouse = environment.warehouse
    cells = [(r, c) for r in range(warehouse.rows) for c in range(warehouse.cols)
             if warehouse.is_valid((r, c))]
    frames = []
    for _ in range(config.measurement_steps):
        context = environment.decision_context()
        transition = environment.step(policy.select_action(context, explore=False))
        frame = {"t": transition.observation.tick,
                 "hidden": dict(simulation.last_hidden_states),
                 "reports": dict(simulation.last_observations),
                 "risk": {cell: simulation.risk_map.risk(cell) for cell in cells},
                 "robots": {robot.robot_id: robot.position
                            for robot in transition.observation.robots}}
        stored = trace["by_frame"].get(frame["t"])
        if stored is None or max(abs(frame["risk"][(r, c)] - stored["risk"][r][c])
                                 for r, c in cells) > 1e-4:
            raise ValueError(f"replay diverges from the stored demo trace at frame {frame['t']}")
        frames.append(frame)
        if transition.done:
            break
    segments = dict(simulation.cell_to_segment) or {cell: cell for cell in cells}
    return frames, {"warehouse": warehouse, "cells": cells, "segments": segments}


def _grid(axis, warehouse, values, *, cmap=None, colors=None, vmin=0.0, vmax=1.0):
    """Draw one value per free cell; obstacles are dark. Returns the image for colorbars."""
    image = None
    if cmap is not None:
        grid = np.full((warehouse.rows, warehouse.cols), np.nan)
        for (r, c), value in values.items():
            grid[r, c] = value
        image = axis.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
    for r in range(warehouse.rows):
        for c in range(warehouse.cols):
            if not warehouse.is_valid((r, c)):
                axis.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color=OBSTACLE, linewidth=0))
            elif colors is not None:
                axis.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color=colors[(r, c)],
                                             linewidth=0))
    axis.set_xlim(-.5, warehouse.cols - .5)
    axis.set_ylim(warehouse.rows - .5, -.5)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal")
    axis.grid(False)
    return image


def _robots(axis, robots, *, size=34, labels=True):
    for robot_id, (r, c) in sorted(robots.items()):
        axis.scatter([c], [r], s=size, color="white", edgecolors="black", linewidths=0.8, zorder=4)
        if labels:
            axis.text(c, r, robot_id.split("-")[-1], ha="center", va="center", fontsize=5.5,
                      zorder=5)


def segment_colors(segments: dict) -> dict:
    """Distinct pastel color per segment, stable across runs."""
    palette = plt.get_cmap("tab20").colors + plt.get_cmap("Pastel1").colors
    order = {segment: index for index, segment in enumerate(sorted(set(segments.values()), key=str))}
    return {cell: palette[order[segment] % len(palette)] for cell, segment in segments.items()}


def maps_figure(trace: dict, destination: Path) -> Path:
    """The three maps with their aisle segments; the small map also shows one sensing footprint."""
    from mapf_warehouse.experiments.m3_routing import proposal_map, segment_mapping
    _, demo = replay_demo(trace)
    small, small_segments = demo["warehouse"], demo["segments"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.7),
                                 gridspec_kw={"width_ratios": [0.8, 2.75, 2.2]})
        _grid(axes[0], small, None, colors=segment_colors(small_segments))
        robot = (2, 1)
        footprint = {s for cell, s in small_segments.items()
                     if abs(cell[0] - robot[0]) + abs(cell[1] - robot[1]) <= 1}
        for cell, segment in small_segments.items():
            if segment in footprint:
                axes[0].add_patch(plt.Rectangle((cell[1] - .5, cell[0] - .5), 1, 1, fill=False,
                                                edgecolor="black", linewidth=1.1, zorder=3))
        _robots(axes[0], {"robot-0": robot}, labels=False)
        axes[0].set_title(f"Small map ({small.rows}×{small.cols}),\n"
                          f"{len(set(small_segments.values()))} segments", fontsize=7)
        for axis, name in zip(axes[1:], (MAP1_NAME, MAP2_NAME), strict=True):
            warehouse = proposal_map(str(ROOT), name)
            mapping = segment_mapping(str(ROOT), name)
            colors = segment_colors(mapping)
            rgb = np.ones((warehouse.rows, warehouse.cols, 3))
            for r in range(warehouse.rows):
                for c in range(warehouse.cols):
                    rgb[r, c] = colors[(r, c)][:3] if (r, c) in colors else (0.23, 0.23, 0.23)
            axis.imshow(rgb, origin="upper", interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            axis.set_title(f"{MAP_LABELS[name]} ({warehouse.rows}×{warehouse.cols}), "
                           f"{len(set(mapping.values())):,} segments", fontsize=7)
        fig.subplots_adjust(left=0.005, right=0.995, top=0.8, bottom=0.02, wspace=0.06)
        return _save(fig, destination, "fig_maps")


MAP1_NAME, MAP2_NAME = "warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2"
SNAPSHOT_FRAME = 3
PROBE_FRAMES = 30


def m1_loop_figure(trace: dict, destination: Path) -> Path:
    """One frame of the demo replay: truth, reports, HMM risk, oracle risk; and the probe filter."""
    frames, demo = replay_demo(trace)
    warehouse, cells = demo["warehouse"], demo["cells"]
    frame = next(f for f in frames if f["t"] == SNAPSHOT_FRAME)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.0, 1.85))
        grid = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.1,
                                left=0.005, right=0.56, top=0.83, bottom=0.22)
        right = fig.add_gridspec(1, 1, left=0.695, right=0.995, top=0.83, bottom=0.22)
        titles = ("(a) Hidden state $Z$", "(b) Reports this tick", "(c) HMM risk $\\rho$",
                  "(d) Oracle risk")
        axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
        _grid(axes[0], warehouse, None, colors={c: STATE_COLORS[frame["hidden"][c]] for c in cells})
        report_colors = {c: (REPORT_COLORS[frame["reports"][c]] if frame["reports"][c] else "white")
                         for c in cells}
        _grid(axes[1], warehouse, None, colors=report_colors)
        for (r, c) in cells:
            if frame["reports"][(r, c)] is None:
                axes[1].text(c, r, "–", ha="center", va="center", fontsize=6, color="#777777")
        image = _grid(axes[2], warehouse, frame["risk"], cmap="Reds")
        _grid(axes[3], warehouse, {c: float(frame["hidden"][c] != "FREE") for c in cells},
              cmap="Reds")
        for axis, title in zip(axes, titles, strict=True):
            _robots(axis, frame["robots"], size=26)
            axis.set_title(title, fontsize=7)
        colorbar = fig.colorbar(image, cax=fig.add_subplot(grid[0, 4]))
        colorbar.ax.tick_params(labelsize=6)
        handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLORS[s]) for s in STATE_COLORS]
        handles += [plt.Rectangle((0, 0), 1, 1, color=REPORT_COLORS[s]) for s in REPORT_COLORS]
        handles += [plt.Line2D([], [], color="#888888", marker="|", linestyle="none")]
        names = ["Free", "Congested", "Blocked", "report: clear", "busy", "stuck", "no report"]
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=7,
                   fontsize=6, frameon=False, handlelength=1, columnspacing=0.9)
        # (e) the filter at the probe cell over the first frames, with hidden truth.
        axis = fig.add_subplot(right[0, 0])
        probe = tuple(trace["by_frame"][1]["probe"]["pos"])
        stored = [trace["by_frame"][t] for t in range(1, PROBE_FRAMES + 1)]
        times = [f["t"] for f in stored]
        axis.plot(times, [f["probe"]["post"][0] for f in stored], color="#2364aa", linewidth=1.2,
                  marker="o", markersize=2.2)
        truth = {f["t"]: f["hidden"][probe] for f in frames}
        for t in times:
            axis.axvspan(t - .5, t + .5, ymin=0, ymax=0.06, color=STATE_COLORS[truth[t]],
                         linewidth=0)
        for name, color in REPORT_COLORS.items():
            hits = [f["t"] for f in stored if f["probe"]["report"] == name]
            axis.scatter(hits, [1.08] * len(hits), marker="v", s=12, color=color, zorder=4)
        missing = [f["t"] for f in stored if f["probe"]["report"] is None]
        axis.scatter(missing, [1.08] * len(missing), marker="|", s=12, color="#888888")
        axis.set_ylim(0, 1.14)
        axis.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        axis.set_ylabel("Filtered $P(Z=F)$", fontsize=7)
        axis.set_xlim(0.5, PROBE_FRAMES + 0.5)
        axis.set_xlabel("Frame", fontsize=7)
        axis.set_title(f"(e) Cell {probe}: reports (top), belief, hidden state (bottom)",
                       fontsize=7)
        axis.tick_params(labelsize=6)
        return _save(fig, destination, "fig_m1_loop")


DECISION_FRAME = 3


def decision_figure(trace: dict, destination: Path) -> Path:
    """The demo assignment: frame-2 risk, candidate pickup paths and both greedy scores."""
    from mapf_warehouse.algorithms.astar import astar
    from mapf_warehouse.models import Warehouse
    shape = trace["warehouse"]
    warehouse = Warehouse(shape["rows"], shape["cols"],
                          obstacles={tuple(cell) for cell in shape["obstacles"]})
    decision = trace["by_frame"][DECISION_FRAME]["dec"]
    snapshot = trace["by_frame"][DECISION_FRAME - 1]["risk"]
    before = trace["by_frame"][DECISION_FRAME]["before"]
    pickup = tuple(decision["task"][1])
    alpha = trace["config"]["policy_risk_weight"]
    candidates = decision["cands"]
    colors = ("#2364aa", "#c0392b", "#2a9d55")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw={"width_ratios": [1, 1.25]})
        risk = {(r, c): snapshot[r][c] for r in range(warehouse.rows) for c in range(warehouse.cols)
                if snapshot[r][c] is not None}
        _grid(axes[0], warehouse, risk, cmap="Reds")
        for (robot, _d, _risk, _idle), color in zip(candidates, colors, strict=True):
            path = astar(warehouse, tuple(before[robot]), pickup)
            rows, cols = zip(*path, strict=True)
            axes[0].plot(cols, rows, color=color, linewidth=1.6, alpha=0.9)
            r, c = before[robot]
            axes[0].scatter([c], [r], s=40, color="white", edgecolors=color, linewidths=1.4, zorder=4)
            axes[0].text(c, r, robot.split("-")[-1], ha="center", va="center", fontsize=6, zorder=5)
        axes[0].scatter([pickup[1]], [pickup[0]], marker="*", s=90, color="gold",
                        edgecolors="black", linewidths=0.6, zorder=6)
        axes[0].set_title("Risk used (frame 2) and pickup paths", fontsize=6.5)
        labels = [robot.replace("robot-", "robot ") for robot, *_ in candidates]
        distance = [d for _, d, _, _ in candidates]
        penalty = [alpha * risk_sum for _, _, risk_sum, _ in candidates]
        y = np.arange(len(candidates))
        axes[1].barh(y, distance, color="#9aa5b1", label="distance $d_i$")
        axes[1].barh(y, penalty, left=distance, color="#e07a1f", label=f"risk term {alpha:g}$R_i$")
        nearest = min(range(len(candidates)), key=lambda i: (distance[i], candidates[i][0]))
        risky = min(range(len(candidates)),
                    key=lambda i: (distance[i] + penalty[i], distance[i], candidates[i][0]))
        for i in range(len(candidates)):
            tags = [name for name, j in (("nearest", nearest), ("risk-aware", risky)) if j == i]
            if tags:
                axes[1].text(distance[i] + penalty[i] + 0.3, i, " + ".join(tags) + " pick",
                             va="center", fontsize=5.5)
        axes[1].set_yticks(y, labels)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, max(d + p for d, p in zip(distance, penalty, strict=True)) * 1.55)
        axes[1].set_xlabel("Greedy cost (lower is chosen)", fontsize=6.5)
        axes[1].tick_params(labelsize=6)
        axes[1].legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2,
                       frameon=False, handlelength=1, columnspacing=0.8)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.2, wspace=0.42)
        return _save(fig, destination, "fig_m2_decision")


SNAPSHOT_FRAMES = (1, 10, 20, 30, 40)


def snapshots_figure(trace: dict, destination: Path) -> Path:
    """Run snapshots from the demo replay: HMM risk, robots and pending pickups."""
    frames, demo = replay_demo(trace)
    warehouse = demo["warehouse"]
    chosen = [f for f in frames if f["t"] in SNAPSHOT_FRAMES]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.0, 1.6))
        grid = fig.add_gridspec(1, len(chosen) + 1, width_ratios=[1] * len(chosen) + [0.06],
                                left=0.005, right=0.965, top=0.84, bottom=0.03, wspace=0.08)
        axes = [fig.add_subplot(grid[0, i]) for i in range(len(chosen))]
        for axis, frame in zip(axes, chosen, strict=True):
            image = _grid(axis, warehouse, frame["risk"], cmap="Reds")
            blocked = [cell for cell in demo["cells"] if frame["hidden"][cell] == "BLOCKED"]
            for r, c in blocked:
                axis.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False, hatch="////",
                                             edgecolor="#555555", linewidth=0))
            for task in trace["by_frame"][frame["t"]]["pending"]:
                r, c = task[1]
                axis.scatter([c], [r], marker="*", s=40, color="gold", edgecolors="black",
                             linewidths=0.5, zorder=4)
            _robots(axis, frame["robots"], size=26)
            totals = trace["by_frame"][frame["t"]]["totals"]
            axis.set_title(f"Frame {frame['t']}: {totals['completed']} done, "
                           f"{totals['remaining']} open", fontsize=6.5)
        colorbar = fig.colorbar(image, cax=fig.add_subplot(grid[0, -1]))
        colorbar.ax.tick_params(labelsize=6)
        return _save(fig, destination, "fig_snapshots")


POLICY_STYLE = {
    "nearest": ("Nearest greedy", "#7f7f7f", "x"), "risk_aware": ("Risk-aware greedy", "#8c6d46", "+"),
    "tabular": ("Tabular Q", "#2364aa", "o"), "dqn": ("DQN", "#c0392b", "s"),
    "double_dqn": ("Double DQN", "#2a9d55", "^"),
    "tabular_v2": ("Tabular v2", "#2364aa", "o"), "dqn_v2": ("DQN v2", "#c0392b", "s"),
    "double_dqn_v2": ("Double DQN v2", "#2a9d55", "^"), "es_v2": ("ES v2", "#6c5b9e", "D"),
    "prior_only": ("Prior-only", "#e07a1f", "v"),
    "busy_robot_wait": ("Busy-robot Wait rule", "#1b8a8f", "P")}
GROUP_LABELS = {"small": "Small", MAP1_NAME: "Map 1", MAP2_NAME: "Map 2"}


def e5_difference_rows(report: Path, metric: str = "measurement_backlog_area",
                       learners=("tabular", "dqn", "double_dqn")) -> list[dict]:
    """Learned minus risk-aware greedy per map and load, from an E5-style comparisons.csv."""
    rows = []
    for row in _read_csv(report / "comparisons.csv"):
        if row["metric"] == metric and row["reference"] == "risk_aware" and row["treatment"] in learners:
            if row.get("status", "complete") != "complete":
                raise ValueError(f"incomplete comparison cannot be plotted: {row}")
            low, high = json.loads(row["bootstrap_interval"])
            rows.append({"group": f"{GROUP_LABELS[row['map']]}, λ={float(row['arrival_rate']):g}",
                         "order": (list(GROUP_LABELS).index(row["map"]), float(row["arrival_rate"])),
                         "policy": row["treatment"], "mean": float(row["mean_difference"]),
                         "low": low, "high": high, "n": int(row["n_pairs"])})
    if not rows:
        raise ValueError(f"no {metric} rows against risk-aware greedy in {report}")
    return rows


def pilot_difference_rows(summary: Path, policies=("es_v2", "dqn_v2", "double_dqn_v2",
                                                   "tabular_v2", "nearest")) -> list[dict]:
    """Policy minus risk-aware greedy total reward per load, from pilot_summary.csv."""
    rows = []
    for row in _read_csv(summary):
        policy = row["policy"].split("[")[0]
        if policy in policies:
            rows.append({"group": f"Small, λ={float(row['arrival_rate']):g}",
                         "order": (0, float(row["arrival_rate"])), "policy": policy,
                         "mean": float(row["mean_difference"]), "low": float(row["ci95_low"]),
                         "high": float(row["ci95_high"]), "n": int(row["paired_episodes"])})
    return rows


def differences_figure(rows: list[dict], destination: Path, name: str, xlabel: str,
                       xlim: tuple[float, float] | None = None, width: float = 3.35) -> Path:
    """Forest plot: one row per map and load, one marker per policy, 95% bootstrap bars."""
    groups = sorted({(r["order"], r["group"]) for r in rows})
    policies = [p for p in POLICY_STYLE if any(r["policy"] == p for r in rows)]
    step = 0.7 / max(1, len(policies))
    with plt.rc_context(STYLE):
        rows_in_legend = -(-len(policies) // 3)
        height = 0.34 * len(groups) + 0.55 + 0.14 * rows_in_legend
        fig, axis = plt.subplots(figsize=(width, height))
        axis.axvline(0, color="#555555", linewidth=0.8)
        for k, policy in enumerate(policies):
            label, color, marker = POLICY_STYLE[policy]
            for index, (_, group) in enumerate(groups):
                match = [r for r in rows if r["group"] == group and r["policy"] == policy]
                if not match:
                    continue
                row = match[0]
                y = index + (k - (len(policies) - 1) / 2) * step
                center, low, high = row["mean"], row["low"], row["high"]
                # Off-axis values print with a true minus sign and a thousands separator.
                value = f"{center:+,.0f}".replace("-", "\u2212")
                if xlim is not None and center < xlim[0]:
                    axis.annotate(f"{label}: {value}", (xlim[0], y), xytext=(2, 0),
                                  textcoords="offset points", fontsize=5.5, color=color,
                                  va="center")
                    continue
                if xlim is not None and center > xlim[1]:
                    axis.annotate(f"{label}: {value}", (xlim[1], y), xytext=(-2, 0),
                                  textcoords="offset points", fontsize=5.5, color=color,
                                  va="center", ha="right")
                    continue
                axis.scatter([center], [y], color=color, marker=marker, s=14, zorder=3,
                             label=label if index == 0 or not any(
                                 r["policy"] == policy for r in rows if r["group"] == groups[0][1])
                             else None)
                axis.hlines(y, max(low, xlim[0]) if xlim else low,
                            min(high, xlim[1]) if xlim else high, color=color, linewidth=1.3)
        axis.set_yticks(range(len(groups)), [g for _, g in groups])
        axis.invert_yaxis()
        if xlim is not None:
            axis.set_xlim(*xlim)
        axis.set_xlabel(xlabel, fontsize=7)
        axis.tick_params(labelsize=6.5)
        handles, names = axis.get_legend_handles_labels()
        unique = dict(zip(names, handles, strict=True))
        fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=min(3, len(unique)),
                   bbox_to_anchor=(0.55, 1.0), fontsize=6, frameon=False, handletextpad=0.3,
                   columnspacing=0.8)
        fig.subplots_adjust(left=0.24, right=0.98, top=1 - (0.1 + 0.14 * rows_in_legend) / height,
                            bottom=0.42 / height)
        return _save(fig, destination, name)


# E5b (drop 15): the v2 learners (all four on the small map, the validation winner on the
# proposal maps), the prior-only control and the busy-robot Wait rule; set after E5b.
E5B_POLICIES = ("es_v2", "dqn_v2", "double_dqn_v2", "tabular_v2", "prior_only", "busy_robot_wait")
E5B_XLIM = None
DIAGNOSTIC_POLICIES = ("nearest", "risk_aware", "tabular", "dqn", "double_dqn")


def e5b_gate_figure(report: Path, destination: Path) -> Path:
    """The prespecified winner and hand rule on all nine held-out map/load cells."""
    gate = _read_csv(report / "gate.csv")
    winners = {row["policy"] for row in gate}
    if len(winners) != 1 or len(gate) != 9 or any(r["outcome"] == "incomplete" for r in gate):
        raise ValueError("E5b figure requires all nine complete confirmatory cells")
    winner = winners.pop()
    rows = e5_difference_rows(report, learners=(winner, "busy_robot_wait"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
        for panel, (map_name, label) in enumerate(GROUP_LABELS.items()):
            axis = axes[panel]
            cells = sorted((r for r in gate if r["map"] == map_name),
                           key=lambda r: float(r["arrival_rate"]))
            axis.axvline(0, color="#777777", linewidth=0.7)
            for index, cell in enumerate(cells):
                rate = float(cell["arrival_rate"])
                for offset, policy in ((-0.13, winner), (0.13, "busy_robot_wait")):
                    row = next(r for r in rows if r["order"] == (panel, rate)
                               and r["policy"] == policy)
                    name, color, marker = POLICY_STYLE[policy]
                    y = index + offset
                    axis.hlines(y, row["low"], row["high"], color=color, linewidth=1.3)
                    axis.scatter(row["mean"], y, color=color, marker=marker, s=22,
                                 label=name if panel == 0 and index == 0 else None, zorder=3)
                if cell["outcome"] in ("win", "loss"):
                    axis.text(0.98, index - 0.13, "*", transform=axis.get_yaxis_transform(),
                              ha="right", va="center", fontsize=10)
            axis.set_yticks(range(len(cells)), [f"λ={float(r['arrival_rate']):g}" for r in cells])
            axis.invert_yaxis()
            axis.set_ylim(2.5, -0.5)
            axis.set_title(f"{label}, n={cells[0]['n_pairs']} task seeds", fontsize=7.5)
            axis.tick_params(labelsize=6.5)
            axis.set_xlabel("Backlog difference (task-ticks)", fontsize=6.5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.75, bottom=0.22, wspace=0.5)
        return _save(fig, destination, "fig_e5b_gate")


def diagnostics_figure(directory: Path, destination: Path) -> Path:
    """Real choices and voluntary waits per episode, per map and load (frozen E5 replays)."""
    rows = _read_csv(directory / "summary.csv")
    groups = sorted({(list(GROUP_LABELS).index(r["map_name"]), float(r["arrival_rate"]),
                      r["map_name"]) for r in rows})
    labels = [f"{GROUP_LABELS[m]}\nλ={rate:g}" for _, rate, m in groups]
    metrics = (("mean_real_choices_per_episode", "Real choices per episode"),
               ("mean_voluntary_waits_per_episode", "Voluntary waits per episode"))
    width = 0.8 / len(DIAGNOSTIC_POLICIES)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.2), sharex=True)
        for axis, (metric, title) in zip(axes, metrics, strict=True):
            for k, policy in enumerate(DIAGNOSTIC_POLICIES):
                label, color, _ = POLICY_STYLE[policy]
                values = []
                for _, rate, map_name in groups:
                    row = one_row(rows, map_name=map_name, policy=policy,
                                  arrival_rate=lambda v, rate=rate: float(v) == rate)
                    values.append(float(row[metric]))
                x = np.arange(len(groups)) + (k - (len(DIAGNOSTIC_POLICIES) - 1) / 2) * width
                axis.bar(x, values, width=width, color=color, label=label)
            axis.set_yscale("symlog", linthresh=1)
            axis.set_title(title, fontsize=7)
            axis.tick_params(labelsize=6)
            axis.grid(axis="x", visible=False)
        axes[1].set_xticks(range(len(groups)), labels)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0),
                   fontsize=6, frameon=False, columnspacing=0.8, handlelength=1)
        fig.subplots_adjust(left=0.11, right=0.99, top=0.84, bottom=0.11, hspace=0.32)
        return _save(fig, destination, "fig_rl_diagnostics")


def one_row(rows, **conditions) -> dict:
    found = [r for r in rows if all(c(r[k]) if callable(c) else r[k] == c
                                    for k, c in conditions.items())]
    if len(found) != 1:
        raise ValueError(f"expected one row for {conditions}, found {len(found)}")
    return found[0]


def whca_schematic(destination: Path) -> Path:
    """Schematic: a vertex conflict, a swap conflict, and the space-time reservation window."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.85), gridspec_kw={"width_ratios": [1, 1, 2.1]})
        for axis, title in zip(axes[:2], ("(a) Vertex conflict", "(b) Swap (edge) conflict"),
                               strict=True):
            for i in range(4):
                axis.plot([i - .5, i - .5], [-.5, 2.5], color="#bbbbbb", linewidth=0.6)
                axis.plot([-.5, 2.5], [i - .5, i - .5], color="#bbbbbb", linewidth=0.6)
            axis.set_xlim(-.6, 2.6)
            axis.set_ylim(2.6, -.6)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            axis.set_title(title, fontsize=7)
            for spine in axis.spines.values():
                spine.set_visible(False)
        arrow = {"arrowstyle": "-|>", "linewidth": 1.4, "mutation_scale": 9}
        # (a) both robots enter the centre cell at the same tick.
        axes[0].annotate("", (1, 1), (0, 1), arrowprops={**arrow, "color": "#2364aa"})
        axes[0].annotate("", (1, 1), (1, 0), arrowprops={**arrow, "color": "#e07a1f"})
        axes[0].scatter([0], [1], s=60, color="#2364aa", zorder=3)
        axes[0].scatter([1], [0], s=60, color="#e07a1f", zorder=3)
        axes[0].scatter([1], [1], s=110, marker="X", color="#c0392b", zorder=4)
        axes[0].text(1, 2.1, "same cell, same tick", ha="center", fontsize=6)
        # (b) neighbours exchange cells on the same tick.
        axes[1].annotate("", (2, 1), (1, 1), arrowprops={**arrow, "color": "#2364aa",
                                                         "connectionstyle": "arc3,rad=-0.35"})
        axes[1].annotate("", (1, 1), (2, 1), arrowprops={**arrow, "color": "#e07a1f",
                                                         "connectionstyle": "arc3,rad=-0.35"})
        axes[1].scatter([1], [1], s=60, color="#2364aa", zorder=3)
        axes[1].scatter([2], [1], s=60, color="#e07a1f", zorder=3)
        axes[1].scatter([1.5], [1], s=110, marker="X", color="#c0392b", zorder=4)
        axes[1].text(1, 2.1, "exchange along one edge", ha="center", fontsize=6)
        # (c) reservation table: robot A (planned first) reserves (cell, tick) pairs in the
        # window; robot B waits in a bay beside cell 3 until A has passed. Row -1 is the bay.
        axis = axes[2]
        window = 8
        path_a = [0, 1, 2, 3, 4, 5, 5, 5, 5]
        planned_b = [-1, -1, -1, -1, 3, 2, 1, 0, 0]
        naive_b = [-1, -1, 3, 2]
        for t in range(window + 1):
            for c in range(-1, 6):
                axis.add_patch(plt.Rectangle((t - .5, c - .5), 1, 1, fill=False,
                                             edgecolor="#dddddd", linewidth=0.5))
        for t, c in enumerate(path_a):
            axis.add_patch(plt.Rectangle((t - .5, c - .5), 1, 1, color="#a9c6e8", linewidth=0))
        axis.axvspan(0, 1, color="#2a9d55", alpha=0.15, linewidth=0)
        axis.plot(range(window + 1), path_a, color="#2364aa", marker="o", markersize=3,
                  linewidth=1.3, label="A, planned first: reserved cells")
        axis.plot(range(len(naive_b)), naive_b, color="#c0392b", linestyle="--", linewidth=1.0,
                  label="B ignoring reservations")
        axis.plot(range(window + 1), planned_b, color="#e07a1f", marker="s", markersize=3,
                  linewidth=1.3, label="B, planned second: waits in the bay")
        axis.scatter([2.5], [2.5], s=70, marker="X", color="#c0392b", zorder=5)
        axis.text(2.75, 1.85, "swap", fontsize=6, color="#c0392b")
        axis.text(0.5, -1.95, "commit\n$h=1$", ha="center", fontsize=5.5, color="#2a7a45")
        axis.annotate("", (window + .45, -2.1), (1.45, -2.1),
                      arrowprops={"arrowstyle": "<->", "linewidth": 0.8, "color": "#333333"},
                      annotation_clip=False)
        axis.text(5, -2.45, "window $w=8$; replan after each move", ha="center", fontsize=6)
        axis.set_xlim(-.6, window + .6)
        axis.set_ylim(5.6, -2.8)
        axis.set_xticks(range(window + 1))
        axis.set_yticks(range(-1, 6), ["bay"] + [f"cell {c}" for c in range(6)])
        axis.set_xlabel("Tick in window", fontsize=7)
        axis.tick_params(labelsize=6)
        axis.grid(False)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.set_title("(c) Space-time reservation table", fontsize=7)
        axis.legend(fontsize=5.5, loc="upper left", bbox_to_anchor=(1.0, 0.95), frameon=False,
                    handlelength=1.6)
        # wspace leaves room for panel (c)'s row labels beside panel (b).
        fig.subplots_adjust(left=0.01, right=0.84, top=0.86, bottom=0.17, wspace=0.3)
        return _save(fig, destination, "fig_whca_window")


def _finished_change(m3: Path, planner: str, level: float) -> float:
    """Mean cost of finished E7 runs at a risk weight over their matched E6 default runs, minus 1."""
    live = _read_csv(m3 / "live.csv")
    reference = {(r["planner"], r["map_name"], r["scenario"], r["seed"]): r["sum_of_costs"]
                 for r in live if r["study"] == "E6" and r["fleet"] == "8"
                 and r["condition"] == "hmm_risk"}
    pairs = [(float(reference[planner, r["map_name"], r["scenario"], r["seed"]]),
              float(r["sum_of_costs"]))
             for r in live if r["study"] == "E7" and r["planner"] == planner
             and r["factor"] == "risk_weight" and float(r["level"]) == level
             and r["status"] == "complete"]
    return float(np.mean([t for _, t in pairs]) / np.mean([b for b, _ in pairs]) - 1)


def planners_figure(m3_report: Path, destination: Path) -> Path:
    """E6 planning time per call by fleet size, and the E7 risk-weight sweep with Proposition 1."""
    e6_rows = _read_csv(m3_report / "e6_summary.csv")
    sweep = _read_csv(m3_report / "e7_sweeps.csv")
    names = (("ca_star", "CA*", "#7f7f7f"), ("whca_star", "WHCA*", "#2364aa"),
             ("ecbs", "W-ECBS", "#c0392b"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.7), gridspec_kw={"height_ratios": [1, 1.3]})
        width = 0.26
        for k, (planner, label, color) in enumerate(names):
            values = [1000 * float(one_row(e6_rows, scope="both", fleet=str(f), planner=planner,
                                           condition="no_risk")["mean_planning_seconds_mean"])
                      for f in (4, 8)]
            axes[0].bar(np.arange(2) + (k - 1) * width, values, width=width, color=color,
                        label=label)
        axes[0].set_xticks(range(2), ["$k=4$", "$k=8$"])
        axes[0].set_ylabel("ms per planner call", fontsize=7)
        axes[0].set_title("(a) E6 planning time, no risk", fontsize=7)
        axes[0].legend(fontsize=6, frameon=False)
        axes[0].tick_params(labelsize=6.5)
        for planner, label, color in names[1:]:
            rows = sorted((float(r["level"]), r) for r in sweep if r["scope"] == "both"
                          and r["planner"] == planner and r["factor"] == "risk_weight"
                          and r["metric"] == "sum_of_costs")
            levels = [0.3] + [level for level, _ in rows]
            change = [0.0] + [100 * (float(r["relative_change"]) if r["relative_change"]
                                     else _finished_change(m3_report.parent, planner, level))
                              for level, r in rows]
            order = np.argsort(levels)
            axes[1].plot(np.array(levels)[order], np.array(change)[order], color=color,
                         marker="o", markersize=3, linewidth=1.2, label=label)
            for level, row in rows:
                capped = int(row["planned"]) - int(row["complete"])
                if capped:
                    # ECBS's note sits above its line; WHCA*'s below its own line, clear of ECBS's.
                    offset, align = ((-62, 3), "left") if planner == "ecbs" else ((6, -30), "right")
                    axes[1].annotate(f"{capped} of {row['planned']} capped",
                                     (level, 100 * _finished_change(m3_report.parent, planner,
                                                                    level)),
                                     xytext=offset, textcoords="offset points", fontsize=5.5,
                                     color=color, ha=align)
        axes[1].axvspan(1, 5.4, color="#c0392b", alpha=0.07, linewidth=0)
        axes[1].text(5.3, 6, "Proposition 1 gives no guarantee\n"
                     "when $\\beta\\geq1$ and risk spans $[0,1]$",
                     fontsize=5.5, ha="right", va="bottom", color="#7a1f17")
        axes[1].axvline(0.3, color="#555555", linestyle=":", linewidth=0.9)
        axes[1].text(0.36, 95, "default\n$\\beta=0.3$", fontsize=5.5, color="#555555")
        axes[1].set_xlim(-0.15, 5.4)
        axes[1].set_xlabel(r"Risk weight $\beta$", fontsize=7)
        axes[1].set_ylabel("Sum of costs vs default (%)", fontsize=7)
        axes[1].set_title("(b) E7 risk-weight sweep, $k=8$, finished runs", fontsize=7)
        axes[1].legend(fontsize=6, frameon=False, loc="upper left")
        axes[1].tick_params(labelsize=6.5)
        fig.subplots_adjust(left=0.14, right=0.98, top=0.94, bottom=0.1, hspace=0.42)
        return _save(fig, destination, "fig_m3_planners")


PLACEMENT = (("hmm_risk", "HMM risk in both", "#2364aa"),
             ("hmm_assignment", "HMM risk in assignment only", "#e07a1f"),
             ("hmm_planner", "HMM risk in routing only", "#2a9d55"),
             ("oracle_planner", "Oracle risk in routing only", "#c0392b"))


def placement_figure(report: Path, destination: Path) -> Path:
    """E9 focused cases: where risk enters (two seeds per map; descriptive)."""
    rows = _read_csv(report / "summary.csv")
    for row in rows:
        row["map_name"] = json.loads(row["group"])["map_name"]
    metrics = (("measurement_blocked_move_attempts", "Blocked entry attempts"),
               ("measurement_movement_delays", "Movement delays"))
    maps = (MAP1_NAME, MAP2_NAME)
    width = 0.8 / len(PLACEMENT)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.9))
        for axis, (metric, title) in zip(axes, metrics, strict=True):
            for k, (variant, label, color) in enumerate(PLACEMENT):
                values = [float(one_row(rows, map_name=m, variant=variant, metric=metric)["mean"])
                          for m in maps]
                axis.bar(np.arange(2) + (k - 1.5) * width, values, width=width, color=color,
                         label=label)
            axis.set_xticks(range(2), [MAP_LABELS[m] for m in maps])
            axis.set_title(title, fontsize=7)
            axis.tick_params(labelsize=6.5)
            axis.grid(axis="x", visible=False)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.03),
                   fontsize=5.5, frameon=False, columnspacing=0.6, handlelength=1)
        fig.subplots_adjust(left=0.1, right=0.99, top=0.7, bottom=0.12, wspace=0.3)
        return _save(fig, destination, "fig_e9_placement")


HEADROOM_RULES = (("busy_robot_wait", "Wait for a sooner busy robot", "#6c5b9e"),
                  ("risk_aware_0", "Greedy, $\\alpha=0$", "#7f7f7f"),
                  ("risk_aware_2.5", "Greedy, $\\alpha=2.5$", "#9aa5b1"),
                  ("risk_aware_10", "Greedy, $\\alpha=10$", "#8c6d46"),
                  ("risk_aware_20", "Greedy, $\\alpha=20$", "#c49a6c"))


def headroom_figure(directory: Path, destination: Path) -> Path:
    """Hand rules against risk-aware greedy, and the noise in one-decision rollout targets."""
    rows = _read_csv(directory / "summary.csv")
    noise = _read_csv(directory / "target_noise_summary.csv")
    loads = sorted({float(r["arrival_rate"]) for r in rows})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.3, 1]})
        step = 0.7 / len(HEADROOM_RULES)
        for k, (policy, label, color) in enumerate(HEADROOM_RULES):
            for index, rate in enumerate(loads):
                row = one_row(rows, policy=policy, arrival_rate=lambda v, rate=rate: float(v) == rate)
                y = index + (k - (len(HEADROOM_RULES) - 1) / 2) * step
                axes[0].scatter([float(row["mean_difference"])], [y], color=color, s=12, zorder=3,
                                label=label if index == 0 else None)
                axes[0].hlines(y, float(row["ci95_low"]), float(row["ci95_high"]), color=color,
                               linewidth=1.3)
        axes[0].axvline(0, color="#555555", linewidth=0.8)
        axes[0].set_yticks(range(len(loads)), [f"λ={rate:g}" for rate in loads])
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Total reward minus risk-aware greedy ($\\alpha=5$)", fontsize=7)
        axes[0].set_title("(a) Hand rules, validation seeds", fontsize=7, pad=30)
        axes[0].legend(fontsize=5.5, frameon=False, loc="lower center", ncol=3,
                       bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.6)
        axes[0].tick_params(labelsize=6.5)
        kinds = [(float(r["arrival_rate"]), r["action"], r["busy_robot_sooner"] == "True", r)
                 for r in noise]
        kinds.sort(key=lambda k: (k[0], k[1], k[2]))
        labels = []
        for index, (rate, action, sooner, row) in enumerate(kinds):
            name = "assign another robot" if action == "robot" else (
                "Wait, busy robot sooner" if sooner else "Wait, otherwise")
            labels.append(f"λ={rate:g}: {name} (n={row['decisions']})")
            signal, spread = float(row["mean_signal"]), float(row["mean_noise_sd"])
            axes[1].hlines(index, signal - spread, signal + spread, color="#bbbbbb", linewidth=3)
            axes[1].scatter([signal], [index], color="#2364aa" if sooner else "#333333", s=14,
                            zorder=3)
        axes[1].axvline(0, color="#555555", linewidth=0.8)
        axes[1].set_yticks(range(len(kinds)), labels)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Discounted 100-tick return minus greedy's", fontsize=7)
        axes[1].set_title("(b) One-decision signal (dot) and noise SD (bar)", fontsize=7)
        axes[1].tick_params(labelsize=6)
        fig.subplots_adjust(left=0.07, right=0.995, top=0.8, bottom=0.19, wspace=0.95)
        return _save(fig, destination, "fig_headroom")


def learning_v1_v2(v1: Path, v2: Path, destination: Path) -> Path:
    """Validation reward minus each run's own risk-aware greedy baseline, for v1 and v2 learners.

    ``v2`` holds one ``train-<learner>`` directory per v2 learner.
    ES pairs count as two simulations so the horizontal budgets are comparable.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=False)
        sources = ((axes[0], [v1], ("tabular", "dqn", "double_dqn"), "(a) v1"),
                   (axes[1], sorted(v2.glob("train-*")),
                    ("tabular_v2", "dqn_v2", "double_dqn_v2", "es_v2"), "(b) v2"))
        for axis, directories, learners, title in sources:
            seeds_seen = set()
            for directory in directories:
                baseline = json.loads((directory / "manifest.json").read_text())[
                    "baseline_validation_mean_reward"]["risk_aware"]
                curves = [r for r in _read_csv(directory / "report/learning_curves.csv")
                          if r["status"] == "complete" and r["learner"] in learners]
                for learner in learners:
                    by_episode = defaultdict(list)
                    for row in curves:
                        if row["learner"] == learner:
                            simulations = float(row["episode"]) * (2 if learner == "es_v2" else 1)
                            by_episode[simulations].append(
                                float(row["validation_mean_reward"]) - baseline)
                            seeds_seen.add(row["training_seed"])
                    if not by_episode:
                        continue
                    episodes = sorted(by_episode)
                    values = [by_episode[e] for e in episodes]
                    label, color, marker = POLICY_STYLE[learner]
                    axis.plot(episodes, [np.mean(v) for v in values], color=color, marker=marker,
                              markersize=2.2, linewidth=1.1, label=label)
                    if len(values[0]) > 1:
                        axis.fill_between(episodes, [min(v) for v in values],
                                          [max(v) for v in values], color=color, alpha=0.12,
                                          linewidth=0)
            axis.axhline(0, color="#8c6d46", linestyle=":", linewidth=1.1)
            axis.set_yscale("symlog", linthresh=300)
            axis.set_title(f"{title}: {len(seeds_seen)} training seed"
                           f"{'s' if len(seeds_seen) != 1 else ''}", fontsize=7, pad=13)
            axis.set_xlabel("Training simulations", fontsize=7)
            axis.tick_params(labelsize=6.5)
            axis.legend(fontsize=5.5, frameon=False, loc="lower center", ncol=4,
                        bbox_to_anchor=(0.5, 0.98), handletextpad=0.3, columnspacing=0.8)
        axes[0].set_ylabel("Validation reward\nminus risk-aware greedy", fontsize=7)
        fig.subplots_adjust(left=0.1, right=0.995, top=0.85, bottom=0.2, wspace=0.18)
        return _save(fig, destination, "fig_learning_v1_v2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    results = ROOT / "results/paper"
    parser.add_argument("--m1", type=Path, default=results / "m1/drop04-heldout")
    parser.add_argument("--m2-training", type=Path, default=results / "m2/train-v1")
    parser.add_argument("--m2-v2", type=Path, default=results / "m2/train-v2",
                        help="directory with one train-<learner> folder per v2 learner")
    parser.add_argument("--e5-report", type=Path, default=results / "m2/e5-v1/report")
    parser.add_argument("--e5b-report", type=Path, default=results / "m2/e5b-v1/report")
    parser.add_argument("--pilot-summary", type=Path,
                        default=results / "m2/pilot-v2/evaluation/pilot_summary.csv")
    parser.add_argument("--diagnostics", type=Path, default=results / "m2/diagnostics-v1")
    parser.add_argument("--headroom", type=Path, default=results / "m2/headroom-v1")
    parser.add_argument("--m3-report", type=Path, default=results / "m3/heldout-v1/report")
    parser.add_argument("--e9-report", type=Path, default=results / "e9/primary-v1/report")
    parser.add_argument("--e9-secondary", type=Path, default=results / "e9/secondary-v1/report")
    parser.add_argument("--output", type=Path, default=PAPER / "figures")
    names = ("e1", "e4", "e7", "e9", "maps", "m1", "decision", "snapshots", "e5", "e5b", "gate", "pilot",
             "diagnostics", "whca", "planners", "placement", "headroom", "learning")
    parser.add_argument("--only", choices=names, action="append",
                        help="draw only these figures (default: all)")
    args = parser.parse_args()
    trace = demo_trace()
    figures = {
        "e1": lambda: e1_accuracy(args.m1, args.output),
        "e4": lambda: e4_learning(args.m2_training, args.output),
        "e7": lambda: e7_static(args.m3_report, args.output),
        "e9": lambda: e9_primary(args.e9_report, args.output),
        "maps": lambda: maps_figure(trace, args.output),
        "m1": lambda: m1_loop_figure(trace, args.output),
        "decision": lambda: decision_figure(trace, args.output),
        "snapshots": lambda: snapshots_figure(trace, args.output),
        "e5": lambda: differences_figure(
            e5_difference_rows(args.e5_report), args.output, "fig_e5_differences",
            "Backlog area, learned − risk-aware greedy (task-ticks)"),
        "e5b": lambda: differences_figure(
            e5_difference_rows(args.e5b_report, learners=E5B_POLICIES), args.output,
            "fig_e5b_differences", "Backlog area, policy − risk-aware greedy (task-ticks)",
            xlim=E5B_XLIM, width=7.0),
        "gate": lambda: e5b_gate_figure(args.e5b_report, args.output),
        "pilot": lambda: differences_figure(
            pilot_difference_rows(args.pilot_summary), args.output, "fig_pilot_differences",
            "Total reward, policy − risk-aware greedy", xlim=(-1300, 1300)),
        "diagnostics": lambda: diagnostics_figure(args.diagnostics, args.output),
        "whca": lambda: whca_schematic(args.output),
        "planners": lambda: planners_figure(args.m3_report, args.output),
        "placement": lambda: placement_figure(args.e9_secondary, args.output),
        "headroom": lambda: headroom_figure(args.headroom, args.output),
        "learning": lambda: learning_v1_v2(args.m2_training, args.m2_v2, args.output),
    }
    for name in args.only or figures:
        print(figures[name]())


if __name__ == "__main__":
    main()
