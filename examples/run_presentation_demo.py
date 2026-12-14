"""Execute the shared M1/M2/M3 simulator, then save an offline visual replay.

The animation shows recorded executed positions, not a separate simulator or
planned paths. Run from the repository root; see docs/presentation_demo.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

from mapf_warehouse.assignment import AssignAction
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import build_environment, build_policy

LEARNED_MODEL = "results/hmm_segment_learning_m1_c3/learned_model.json"


def record_demo(config: EpisodeConfig) -> dict:
    """Record public simulation state without changing policy or planner inputs."""
    environment, simulation, _ = build_environment(config)
    policy = build_policy(config)
    probe = (0, 1)
    frames = []
    totals = {"generated": 0, "completed": 0, "movement_delays": 0, "blocked_entries": 0,
              "vertex_collisions": 0, "edge_swap_collisions": 0}
    for _ in range(config.measurement_steps):
        context = environment.decision_context()
        action = policy.select_action(context, explore=False)
        before = {robot.robot_id: robot.position for robot in context.observation.robots}
        prior = simulation.risk_map.probabilities_at(probe)
        transition = environment.step(action)
        after = {robot.robot_id: robot.position for robot in transition.observation.robots}
        # Check actual execution independently of the simulator's counters.
        if len(set(after.values())) != len(after):
            raise RuntimeError("demo execution contains a vertex collision")
        robot_ids = list(before)
        for i, first in enumerate(robot_ids):
            for second in robot_ids[i + 1:]:
                if before[first] == after[second] and before[second] == after[first]:
                    raise RuntimeError("demo execution contains an edge-swap collision")
        info = transition.info
        totals["generated"] += len(info["arrived_task_ids"])
        totals["completed"] += len(info["completed_task_ids"])
        totals["movement_delays"] += int(info["movement_delays"])
        totals["blocked_entries"] += int(info["blocked_move_attempts"])
        totals["vertex_collisions"] += int(info["committed_vertex_collisions"])
        totals["edge_swap_collisions"] += int(info["committed_edge_swap_collisions"])
        risks = [[simulation.risk_map.risk((r, c)) if environment.warehouse.is_valid((r, c))
                  else None for c in range(environment.warehouse.cols)]
                 for r in range(environment.warehouse.rows)]
        frame = {
            "tick": transition.observation.tick,
            "risk": risks,
            "robots": [asdict(robot) for robot in transition.observation.robots],
            "positions_before": before,
            "m1_probe": {
                "position": probe, "prior": prior,
                "report": simulation.last_observations[probe],
                "posterior": simulation.risk_map.probabilities_at(probe),
            },
            "m2_decision": {
                "tick": context.observation.tick,
                "oldest_task": (asdict(context.observation.pending_tasks[0])
                                if context.observation.pending_tasks else None),
                "candidates": [asdict(candidate) for candidate in context.candidates],
                "action": (f"assign {action.robot_id}" if isinstance(action, AssignAction)
                           else "wait"),
            },
            "pending_tasks": [asdict(task) for task in transition.observation.pending_tasks],
            "info": info,
            "totals": {**totals, "remaining": int(info["unfinished_count"])},
        }
        frames.append(frame)
        if frame["tick"] % 10 == 0 or transition.done:
            print(f"tick {frame['tick']:2}: completed={totals['completed']:2}, "
                  f"unfinished={info['unfinished_count']:2}, "
                  f"delays={totals['movement_delays']:2}, "
                  f"blocked entries={totals['blocked_entries']:2}")
        if transition.done:
            break
    return {
        "config": config.to_dict(),
        "warehouse": {"rows": environment.warehouse.rows, "cols": environment.warehouse.cols,
                      "obstacles": sorted(environment.warehouse.obstacles)},
        "frames": frames,
        "summary": frames[-1]["totals"],
        "labels": {
            "m1": "Frozen learned HMM; noisy nearby reports; risk = P(non-free)",
            "m2": "Risk-aware greedy assignment (no training or DQN)",
            "m3": "Rolling WHCA*: window 8, commit 1, beta 0.3",
            "visual": "Replay of executed positions from this Python run; not planned routes",
        },
    }


def render_replay(record: dict, output: Path, *, interval: int, html: bool) -> None:
    """Use matplotlib's bundled HTML player; no web server or video encoder."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation

    frames = record["frames"]
    fig, (grid, panel) = plt.subplots(1, 2, figsize=(12, 7),
                                    gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.06, right=.97, top=.83, bottom=.14, wspace=.23)
    fig.suptitle("Warehouse pipeline | recorded simulation replay", fontsize=17, y=.97)
    fig.text(.5, .91, "Learned HMM  →  risk-aware greedy assignment  →  rolling WHCA*",
             ha="center", fontsize=11)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#374151")
    heat = grid.imshow(np.array(frames[0]["risk"], dtype=float), vmin=0, vmax=1, cmap=cmap)
    grid.set_xticks(range(record["warehouse"]["cols"]))
    grid.set_yticks(range(record["warehouse"]["rows"]))
    grid.set_xlabel("Column")
    grid.set_ylabel("Row")
    grid.set_xticks(np.arange(-.5, record["warehouse"]["cols"], 1), minor=True)
    grid.set_yticks(np.arange(-.5, record["warehouse"]["rows"], 1), minor=True)
    grid.grid(which="minor", color="white", linewidth=1)
    grid.tick_params(which="minor", bottom=False, left=False)
    colorbar = fig.colorbar(heat, ax=grid, fraction=.046, pad=.04)
    colorbar.set_label("M1 estimated risk = P(non-free)")
    colors = ("#2563eb", "#7c3aed", "#059669", "#be185d")
    markers, labels, trails = [], [], []
    for i in range(record["config"]["fleet_size"]):
        marker, = grid.plot([], [], "o", color=colors[i], markersize=15,
                            markeredgecolor="white", markeredgewidth=2, zorder=4)
        label = grid.text(0, 0, str(i), color="white", fontsize=10, ha="center",
                          va="center", fontweight="bold", zorder=5)
        trail, = grid.plot([], [], color=colors[i], linewidth=2, alpha=.65)
        markers.append(marker)
        labels.append(label)
        trails.append(trail)
    grid.plot([1], [0], "s", markersize=27, markerfacecolor="none",
              markeredgecolor="black", markeredgewidth=1.5)
    panel.axis("off")
    panel_text = panel.text(0, 1, "", transform=panel.transAxes, va="top",
                            family="monospace", fontsize=10.5, linespacing=1.45)
    fig.text(.06, .055, "Circles: robots 0–3    Lines: recent executed motion    "
             "Dark cells: shelves    Square: M1 probe (0, 1)", fontsize=10)
    fig.text(.06, .025, f"{len(frames)}-tick illustrative scenario, not benchmark evidence. "
             "Backlog may remain at the measurement horizon.", fontsize=9, color="#4b5563")

    def update(index: int):
        frame = frames[index]
        heat.set_data(np.array(frame["risk"], dtype=float))
        grid.set_title(f"Actual positions after tick {frame['tick']}", pad=12)
        for i, robot in enumerate(frame["robots"]):
            row, col = robot["position"]
            markers[i].set_data([col], [row])
            labels[i].set_position((col, row))
            history = [f["robots"][i]["position"] for f in frames[max(0, index - 5):index + 1]]
            trails[i].set_data([p[1] for p in history], [p[0] for p in history])
        probe, decision, info, totals = (frame[k] for k in
                                         ("m1_probe", "m2_decision", "info", "totals"))
        old_risk = 1 - probe["prior"]["FREE"]
        new_risk = 1 - probe["posterior"]["FREE"]
        task = decision["oldest_task"]
        oldest = task["task_id"] if task else "none"
        candidates = ", ".join(c["robot_id"].replace("robot-", "")
                               for c in decision["candidates"]) or "none"
        panel_text.set_text(
            f"M1 | SENSE AND FILTER\n"
            f"Probe report: {probe['report'] or 'missing / unobserved'}\n"
            f"Risk before → after: {old_risk:.3f} → {new_risk:.3f}\n\n"
            f"M2 | ASSIGN (decision tick {decision['tick']})\n"
            f"Oldest task: {oldest}\n"
            f"Eligible candidate robots: {candidates}\n"
            f"Action: {decision['action']}\n"
            f"Assignment uses the previous tick's belief.\n\n"
            f"M3 | PLAN AND EXECUTE\n"
            f"Planner called: {bool(info['planner_called'])}\n"
            f"Planning failed: {bool(info['planning_failed'])}\n"
            f"This tick: {info['movement_delays']} delays, "
            f"{info['blocked_move_attempts']} blocked\n\n"
            f"RUN TOTALS\n"
            f"Generated {totals['generated']}  Completed {totals['completed']}  "
            f"Unfinished {totals['remaining']}\n"
            f"Delays {totals['movement_delays']}  Blocked entries {totals['blocked_entries']}\n"
            f"Committed collisions: {totals['vertex_collisions'] + totals['edge_swap_collisions']}"
        )
        return [heat, panel_text, *markers, *labels, *trails]

    update(len(frames) - 1)
    fig.savefig(output / "snapshot.png", dpi=140)
    if html:
        animation = FuncAnimation(fig, update, frames=len(frames), interval=interval, repeat=False)
        player = animation.to_jshtml(embed_frames=True, default_mode="once")
        # Matplotlib's player normally loads Font Awesome from a CDN. Replace
        # its icons with text so every control remains usable without network.
        player = re.sub(r'<link\b[^>]*>', '', player)
        for icon, label in {
            "minus": "Slower", "fast-backward": "First", "step-backward": "Previous",
            "play fa-flip-horizontal": "Reverse", "pause": "Pause", "play": "Play",
            "step-forward": "Next", "fast-forward": "Last", "plus": "Faster",
        }.items():
            player = player.replace(f'<i class="fa fa-{icon}"></i>', label)
        page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                "<title>MAPF warehouse recorded replay</title>"
                "<style>body{margin:20px;background:#f5f6f8;font-family:system-ui}"
                "p{max-width:1000px}.animation{background:white;max-width:100%}"
                ".animation img{max-width:100%;height:auto}"
                ".animation .anim-buttons button{width:auto;padding:6px 9px}"
                ".animation input.anim-slider{max-width:90%}</style></head><body>"
                "<h1>Recorded replay of the Python simulation</h1>"
                "<p>This file plays the actual run saved beside it as trace.json. "
                "Press Play or step through frames. It runs offline; it does not run "
                "the Python simulator inside the browser. Circles show executed positions.</p>"
                + player + "</body></html>")
        (output / "replay.html").write_text(page, encoding="utf-8")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/presentation-demo")
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--interval", type=int, default=500, help="replay milliseconds per tick")
    parser.add_argument("--no-html", action="store_true", help="save only trace and PNG")
    args = parser.parse_args()
    if args.steps < 1 or args.interval < 1 or args.seed < 0:
        parser.error("steps and interval must be positive; seed must be nonnegative")
    config = EpisodeConfig(fleet_size=4, arrival_rate=.15, measurement_steps=args.steps,
                           max_steps=args.steps, seed=args.seed, risk_model_path=LEARNED_MODEL)
    print("Executing actual shared simulator: learned HMM / risk-aware greedy / rolling WHCA*")
    record = record_demo(config)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                           text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                             text=True, stderr=subprocess.DEVNULL))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    record["provenance"] = {
        "git_commit": revision, "git_dirty": dirty,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "learned_model_sha256": hashlib.sha256((ROOT / LEARNED_MODEL).read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "trace.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Simulation finished. Rendering recorded replay; this part is not live execution.")
    render_replay(record, args.output, interval=args.interval, html=not args.no_html)
    print(json.dumps(record["summary"], indent=2))
    print(f"Saved trace.json, snapshot.png{'' if args.no_html else ', replay.html'} to "
          f"{args.output.resolve()}")


if __name__ == "__main__":
    main()
