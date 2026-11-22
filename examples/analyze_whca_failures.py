"""WHCA* ablation and failure-mode experiments.

Full run:
    uv run python examples/analyze_whca_failures.py
Quick smoke test:
    uv run python examples/analyze_whca_failures.py --quick
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import random
import statistics
from pathlib import Path
from typing import Any

from mapf_warehouse.algorithms.pure_whca_star import (
    WhcaOptions,
    pure_whca_star,
)
from mapf_warehouse.benchmarks.movingai import generate_instances
from mapf_warehouse.benchmarks.statistics import wilson_interval
from mapf_warehouse.models import Agent, Position, Warehouse

WINDOWS = (5, 10, 20, 30)
CONFIGS: dict[str, WhcaOptions] = {
    "default": WhcaOptions(),
    "no_goal_entry_ordering": WhcaOptions(goal_entry_ordering=False),
    "no_partial_yielding": WhcaOptions(partial_yielding=False),
    "no_strict_progress": WhcaOptions(strict_progress_acceptance=False),
    "no_idle_tail_trimming": WhcaOptions(idle_tail_trimming=False),
    "no_random_priority_orders": WhcaOptions(random_priority_orders=False),
    "no_window_escalation": WhcaOptions(window_escalation=False),
    "all_off": WhcaOptions(
        goal_entry_ordering=False,
        partial_yielding=False,
        strict_progress_acceptance=False,
        idle_tail_trimming=False,
        random_priority_orders=False,
        window_escalation=False,
    ),
}


def _load_stress(path: Path) -> list[dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["scenarios"]
    # Deterministic fallback, matching the stored scenario generator's seed.
    rng = random.Random(42)
    cases = []
    for index in range(30):
        rows, cols = 8, 8
        obstacles = {
            (r, c) for r in range(rows) for c in range(cols)
            if rng.random() < 0.15
        }
        warehouse = Warehouse(rows, cols, obstacles)
        try:
            agents = generate_instances(warehouse, 5, 1, seed=42 + index)[0]
        except ValueError:
            obstacles.clear()
            warehouse = Warehouse(rows, cols, obstacles)
            agents = generate_instances(warehouse, 5, 1, seed=42 + index)[0]
        cases.append({
            "scenario": f"generated_{index + 1:03d}", "rows": rows,
            "cols": cols, "obstacles": [list(p) for p in sorted(obstacles)],
            "agents": [
                {"agent_id": a.agent_id, "start": list(a.start),
                 "goal": list(a.goal)} for a in agents
            ],
        })
    return cases


def _case_to_objects(
    case: dict[str, Any],
) -> tuple[Warehouse, list[Agent]]:
    warehouse = Warehouse(
        int(case["rows"]), int(case["cols"]),
        {tuple(p) for p in case["obstacles"]},
    )
    agents = [
        Agent(
            str(item["agent_id"]), tuple(item["start"]), tuple(item["goal"])
        )
        for item in case["agents"]
    ]
    return warehouse, agents


def _aisle_warehouse() -> Warehouse:
    rows, cols = 16, 24
    obstacles: set[Position] = set()
    # Shelves form blocks with cross-aisles at regular intervals.
    for col in (3, 4, 8, 9, 13, 14, 18, 19):
        for row in range(rows):
            if row % 4 not in (0, 3):
                obstacles.add((row, col))
    return Warehouse(rows, cols, obstacles)


def _random_aisle_cases(count: int, seed: int) -> list[dict[str, Any]]:
    warehouse = _aisle_warehouse()
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    for index in range(count):
        n_agents = rng.randint(20, 40)
        agents = generate_instances(
            warehouse, n_agents, 1, seed=rng.randrange(2**31)
        )[0]
        cases.append({
            "scenario": f"aisle_{index + 1:03d}",
            "rows": warehouse.rows, "cols": warehouse.cols,
            "obstacles": [list(p) for p in sorted(warehouse.obstacles)],
            "agents": [
                {"agent_id": a.agent_id, "start": list(a.start),
                 "goal": list(a.goal)} for a in agents
            ],
        })
    return cases


def _arrival_time(path: list[Position], goal: Position) -> int:
    """Return the first timestep after which the agent stays at its goal."""
    for timestep, position in enumerate(path):
        if position == goal and all(item == goal for item in path[timestep:]):
            return timestep
    return len(path) - 1



def _handmade_cases() -> list[dict[str, Any]]:
    """Small explicit layouts used to try reproducing two failure modes."""
    boxed = Warehouse(
        5, 7,
        {(0, c) for c in range(7)}
        | {(4, c) for c in range(7)}
        | {(1, c) for c in (0, 2, 4, 6)}
        | {(3, c) for c in (0, 2, 4, 6)},
    )
    boxed_agents = [
        Agent("M", (2, 0), (2, 6)),
        Agent("P1", (2, 3), (2, 3)),
        Agent("P2", (1, 3), (1, 3)),
        Agent("P3", (3, 3), (3, 3)),
    ]
    swap = Warehouse(2, 3, set())
    swap_agents = [
        Agent("A", (0, 0), (0, 2)),
        Agent("B", (0, 2), (0, 0)),
    ]
    return [
        {
            "scenario": "handmade_boxed", "rows": boxed.rows,
            "cols": boxed.cols,
            "obstacles": [list(p) for p in sorted(boxed.obstacles)],
            "agents": [
                {"agent_id": a.agent_id, "start": list(a.start),
                 "goal": list(a.goal)} for a in boxed_agents
            ],
        },
        {
            "scenario": "handmade_swap", "rows": swap.rows,
            "cols": swap.cols, "obstacles": [],
            "agents": [
                {"agent_id": a.agent_id, "start": list(a.start),
                 "goal": list(a.goal)} for a in swap_agents
            ],
        },
    ]

def _cost_ratio(
    warehouse: Warehouse, agents: list[Agent], paths: dict[str, list[Position]]
) -> float:
    from collections import deque

    def distance(start: Position, goal: Position) -> int:
        queue = deque([(start, 0)])
        seen = {start}
        while queue:
            pos, d = queue.popleft()
            if pos == goal:
                return d
            for nxt in warehouse.get_neighbors(pos):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, d + 1))
        return 0

    cost = sum(_arrival_time(paths[a.agent_id], a.goal) for a in agents)
    lower = sum(distance(a.start, a.goal) for a in agents)
    return cost / lower if lower else 1.0


def _run_case(
    case: dict[str, Any], config_name: str, window: int
) -> dict[str, Any]:
    warehouse, agents = _case_to_objects(case)
    stats: dict[str, object] = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        paths = pure_whca_star(
            warehouse, agents, window_size=window,
            options=CONFIGS[config_name], stats=stats,
        )
    success = paths is not None
    return {
        "scenario": case["scenario"],
        "dataset": (
            "stress"
            if str(case["scenario"]).startswith(("stress_", "generated_"))
            else "handmade"
            if str(case["scenario"]).startswith("handmade_")
            else "aisle"
        ),
        "n_agents": len(agents), "config": config_name,
        "window_size": window, "success": success,
        "failure_mode": (
            "success" if success else stats.get("failure_reason", "unknown")
        ),
        "makespan": max(
            (_arrival_time(paths[a.agent_id], a.goal) for a in agents),
            default=0,
        ) if success else None,
        "cost_ratio": (
            _cost_ratio(warehouse, agents, paths) if success else None
        ),
        "final_positions": stats.get("final_positions", "{}"),
        "rows": warehouse.rows, "cols": warehouse.cols,
        "obstacles": json.dumps(sorted(warehouse.obstacles)),
        "agents_json": json.dumps([
            {"agent_id": a.agent_id, "start": a.start, "goal": a.goal}
            for a in agents
        ]),
    }


def _make_failure_figure(row: dict[str, Any], out_dir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    obstacles = {tuple(p) for p in json.loads(row["obstacles"])}
    agents = json.loads(row["agents_json"])
    positions = json.loads(row["final_positions"] or "{}")
    rows, cols = int(row["rows"]), int(row["cols"])
    fig, ax = plt.subplots(figsize=(max(5, cols / 3), max(4, rows / 3)))
    for r, c in obstacles:
        ax.add_patch(Rectangle((c, r), 1, 1, color="black"))
    for agent in agents:
        aid = agent["agent_id"]
        goal = tuple(agent["goal"])
        current = tuple(positions.get(aid, agent["start"]))
        ax.scatter(goal[1] + 0.5, goal[0] + 0.5, marker="*", s=110)
        if current == goal:
            ax.scatter(current[1] + 0.5, current[0] + 0.5, marker="s", s=55)
        else:
            ax.scatter(current[1] + 0.5, current[0] + 0.5, marker="o", s=65)
            ax.text(current[1] + 0.5, current[0] + 0.5, aid,
                    ha="center", va="center", fontsize=7)
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_xticks(range(cols + 1))
    ax.set_yticks(range(rows + 1))
    ax.grid(True, linewidth=0.35)
    ax.set_aspect("equal")
    ax.set_title(
        f"{row['scenario']} — {row['config']} — {row['failure_mode']}"
    )
    fig.tight_layout()
    filename = f"failure_{row['scenario']}_{row['config']}.png"
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)
    return filename


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    keys = sorted({
        (r["dataset"], r["config"], r["window_size"]) for r in rows
    })
    for dataset, config, window in keys:
        group = [r for r in rows if (
            r["dataset"], r["config"], r["window_size"]
        ) == (dataset, config, window)]
        successes = sum(bool(r["success"]) for r in group)
        low, high = wilson_interval(successes, len(group))
        makespans = [float(r["makespan"]) for r in group if r["success"]]
        ratios = [float(r["cost_ratio"]) for r in group if r["success"]]
        summary.append({
            "dataset": dataset, "config": config, "window_size": window,
            "n": len(group), "successes": successes,
            "success_rate": successes / len(group) if group else 0,
            "success_ci_low": low, "success_ci_high": high,
            "success_n": len(makespans),
            "median_makespan": (
                statistics.median(makespans) if makespans else None
            ),
            "median_cost_ratio": statistics.median(ratios) if ratios else None,
        })
    return summary


def _write_report(
    summary: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    out_dir: Path,
    report_path: Path,
    quick: bool,
) -> None:
    lines = [
        "# Pure WHCA* Ablation and Failure Analysis",
        "",
        "This report is generated from actual runs in `ablation_results.csv`.",
        (
            "**Scope: quick smoke test only** — one saved stress scenario, "
            "two random aisle instances, two windows, and three configurations. "
            "These results validate the pipeline; they are not the full "
            "ablation."
            if quick
            else
            "Scope: full configured run — saved stress scenarios, 100 random "
            "aisle instances, all eight configurations, and windows 5, 10, "
            "20, and 30."
        ),
        (
            "Successful-run medians use only successful instances; `success_n` "
            "gives the sample size for those medians. Success intervals are 95% "
            "Wilson CIs."
        ),
        "",
        "## Ablation results",
        "",
        (
            "| Dataset | Configuration | Window | Success (95% CI) | "
            "Successful n | Median makespan | Median cost ratio |"
        ),
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for row in summary:
        makespan = (
            row["median_makespan"]
            if row["median_makespan"] is not None else "—"
        )
        ratio = (
            row["median_cost_ratio"]
            if row["median_cost_ratio"] is not None else "—"
        )
        lines.append(
            f"| {row['dataset']} | {row['config']} | {row['window_size']} | "
            f"{row['success_rate']:.3f} ({row['success_ci_low']:.3f}–"
            f"{row['success_ci_high']:.3f}) | {row['success_n']} | "
            f"{makespan} | {ratio} |"
        )
    lines += ["", "## Failure-mode examples", ""]
    descriptions = {
        "no-progress watchdog": (
            "The planner committed windows without improving total true "
            "distance "
            "until the progress watchdog stopped the run. Inspect the parked "
            "robots and remaining route to identify whether yielding or a "
            "different priority order could unlock progress."
        ),
        "exhausted escalation ladder": (
            "The planner could not construct a valid window even after trying "
            "the configured escalation levels. This indicates a local "
            "ordering, reservation, or geometry bottleneck, not a proof of "
            "global infeasibility."
        ),
        "max windows": (
            "The planner reached its finite window budget before every robot "
            "reached its goal. The animation should distinguish slow progress "
            "from a true deadlock."
        ),
        "final conflict": (
            "The completed paths failed the final conflict check. This is a "
            "correctness failure and should be investigated before "
            "performance "
            "comparisons are interpreted."
        ),
    }
    documented = set()
    for row in failures:
        mode = str(row["failure_mode"])
        if mode in documented:
            continue
        documented.add(mode)
        figure_path = None
        if out_dir.resolve().is_relative_to(report_path.parent.resolve()):
            figure_path = (out_dir.resolve() / row["figure"]).relative_to(
                report_path.parent.resolve()
            )
        if figure_path is None:
            import os
            figure_ref = os.path.relpath(
                out_dir.resolve() / row["figure"], report_path.parent.resolve()
            ).replace("\\", "/")
        else:
            figure_ref = str(figure_path).replace("\\", "/")
        lines.extend([
            f"### {mode}", "", f"![Failure configuration]({figure_ref})",
            "",
            descriptions.get(
                mode, "Failure mode reported by the planner statistics."
            ),
            "",
        ])
    cases = {
        "(a) Goal-entry dependency / stress_007": next((
            row for row in failures
            if row["scenario"] == "stress_007"
            and row["config"] == "no_goal_entry_ordering"
        ), None),
        "(b) Robot boxed in by parked robots": next((
            row for row in failures
            if row["scenario"] == "handmade_boxed"
            and row["config"] == "no_partial_yielding"
            and any(
                base["scenario"] == row["scenario"]
                and base["window_size"] == row["window_size"]
                and base["config"] == "default" and base["success"]
                for base in all_rows
            )
        ), None),
        "(c) Two robots trading places": next((
            row for row in failures
            if row["scenario"] == "handmade_swap"
            and row["config"] == "no_strict_progress"
            and any(
                base["scenario"] == row["scenario"]
                and base["window_size"] == row["window_size"]
                and base["config"] == "default" and base["success"]
                for base in all_rows
            )
        ), None),
    }
    explanations = {
        "(a) Goal-entry dependency / stress_007": (
            "With goal-entry ordering disabled, stress_007 reproduces the "
            "dead-end dependency: R2's goal (0, 11) is only reachable through "
            "R10's goal (1, 11). R10 parking first seals the route, so the "
            "ordering mechanism makes R2 finish before R10 parks."
        ),
        "(b) Robot boxed in by parked robots": (
            "This hand-made case tests whether yielding every parked robot at "
            "once is worse than selecting a subset. The figure marks parked "
            "robots, the uncompleted robot, and goals."
        ),
        "(c) Two robots trading places": (
            "This hand-made case tests whether accepting a non-improving "
            "window "
            "allows robots to repeatedly exchange positions. Strict progress "
            "acceptance should reject a window that does not reduce total "
            "true "
            "distance to goals."
        ),
    }
    for label, row in cases.items():
        lines.extend([f"### {label}", ""])
        if row is None:
            message = (
                "Not evaluated in the quick smoke test. Run the full ablation "
                "to "
                "test this mechanism-specific failure."
                if quick else
                "Not reproduced by the completed run. No figure or causal "
                "claim is "
                "provided because the requested failure was not observed."
            )
            lines.extend([message, ""])
            continue
        import os
        figure_ref = os.path.relpath(
            out_dir.resolve() / row["figure"], report_path.parent.resolve()
        ).replace("\\", "/")
        lines.extend([
            f"![Failure configuration]({figure_ref})", "",
            explanations[label], "",
        ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "whca_failure_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/whca_failures")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("docs/whca_failure_analysis.md")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stress_path = Path("examples/mapf_whca_stress_scenarios.json")
    stress = _load_stress(stress_path)
    aisle = _random_aisle_cases(2 if args.quick else 100, args.seed)
    handmade = _handmade_cases()
    if args.quick:
        stress = [case for case in stress if case["scenario"] == "stress_007"]
        configs = ["default", "no_goal_entry_ordering", "all_off"]
        windows = (10, 20)
    else:
        configs = list(CONFIGS)
        windows = WINDOWS
    rows: list[dict[str, Any]] = []
    for dataset_cases in (stress, aisle, handmade):
        for case in dataset_cases:
            for config in configs:
                for window in windows:
                    result = _run_case(case, config, window)
                    rows.append(result)
                    print(
                        f"{result['scenario']} config={config} "
                        f"window={window} "
                        f"success={result['success']}"
                    )
    raw_path = args.out_dir / "ablation_results.csv"
    columns = sorted({key for row in rows for key in row})
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = _summary(rows)
    with (args.out_dir / "ablation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    failures: list[dict[str, Any]] = []
    for row in rows:
        if not row["success"] and row["final_positions"] != "{}":
            row["figure"] = _make_failure_figure(row, args.out_dir)
            failures.append(row)
    _write_report(
        summary, failures, rows, args.out_dir, args.report, args.quick
    )
    print(f"Wrote results and report under {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
