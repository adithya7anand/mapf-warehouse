"""Reproducible MovingAI-style scaling benchmarks for MAPF planners.

Example:
    uv run python examples/benchmark_scaling.py --quick
    uv run python examples/benchmark_scaling.py --maps random-32-32-20 \\
        room-32-32-4 den312d --agents 10 20 40 60 --instances 25
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.benchmarks.movingai import (
    generate_instances,
    generate_synthetic_map,
    load_map,
)
from mapf_warehouse.benchmarks.statistics import wilson_interval
from mapf_warehouse.models import Agent, Position, Warehouse

PLANNERS = {
    "cbs": cbs,
    "ecbs": ecbs,
    "pbs": pbs,
    "prioritized": prioritized_planning,
    "pure_whca_star": pure_whca_star,
    "whca_star": whca_star,
}


def _arrival_time(path: list[Position], goal: Position) -> int:
    """Return the first timestep after which the agent stays at its goal."""
    for timestep, position in enumerate(path):
        if position == goal and all(item == goal for item in path[timestep:]):
            return timestep
    return len(path) - 1


def _true_distance(
    warehouse: Warehouse, start: Position, goal: Position
) -> int:
    from collections import deque

    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        pos, distance = queue.popleft()
        if pos == goal:
            return distance
        for nxt in warehouse.get_neighbors(pos):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, distance + 1))
    raise ValueError(f"Unreachable start/goal pair: {start} -> {goal}")


def _worker(
    conn: Any,
    planner_name: str,
    rows: int,
    cols: int,
    obstacles: set[Position],
    agents: list[Agent],
    window_size: int,
) -> None:
    warehouse = Warehouse(rows, cols, obstacles)
    planner = PLANNERS[planner_name]
    stats: dict[str, int | str] = {}
    tracemalloc.start()
    started = time.perf_counter()
    try:
        if planner_name == "pure_whca_star":
            paths = planner(
                warehouse, agents, window_size=window_size, stats=stats
            )
        elif planner_name == "whca_star":
            paths = planner(warehouse, agents, window_size=window_size)
        elif planner_name == "ecbs":
            paths = planner(warehouse, agents)
        else:
            paths = planner(warehouse, agents)
        runtime = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        result: dict[str, Any] = {
            "success": paths is not None,
            "timed_out": False,
            "runtime_s": runtime,
            "peak_memory_bytes": peak,
            "sum_of_costs": None,
            "makespan": None,
            "lower_bound_ratio": None,
            **stats,
        }
        if paths is not None:
            costs = [_arrival_time(paths[a.agent_id], a.goal) for a in agents]
            result["sum_of_costs"] = sum(costs)
            result["makespan"] = max(costs, default=0)
            lower_bound = sum(
                _true_distance(warehouse, a.start, a.goal) for a in agents
            )
            result["lower_bound_ratio"] = (
                sum(costs) / lower_bound if lower_bound else 1.0
            )
        conn.send(result)
    except Exception as exc:  # noqa: BLE001
        conn.send({
            "success": False,
            "timed_out": False,
            "runtime_s": time.perf_counter() - started,
            "peak_memory_bytes": None,
            "error": f"{type(exc).__name__}: {exc}",
            **stats,
        })
    finally:
        tracemalloc.stop()
        conn.close()


def run_with_timeout(
    planner_name: str,
    warehouse: Warehouse,
    agents: list[Agent],
    window_size: int,
    timeout: float,
) -> dict[str, Any]:
    """Run a planner in an isolated process and terminate it on timeout."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker,
        args=(
            child, planner_name, warehouse.rows, warehouse.cols,
            warehouse.obstacles, agents, window_size,
        ),
    )
    process.start()
    child.close()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join()
        parent.close()
        return {
            "success": False,
            "timed_out": True,
            "runtime_s": timeout,
            "peak_memory_bytes": None,
            "sum_of_costs": None,
            "makespan": None,
            "lower_bound_ratio": None,
            "failure_reason": "timeout",
        }
    if parent.poll():
        result = parent.recv()
    else:
        result = {
            "success": False, "timed_out": False,
            "runtime_s": timeout, "peak_memory_bytes": None,
            "error": f"Worker exited with code {process.exitcode}",
        }
    parent.close()
    return result


def _load_named_map(name: str, seed: int) -> Warehouse:
    root = Path("data/movingai")
    path = root / f"{name}.map"
    if path.exists():
        return load_map(path)
    if name.startswith(("random-", "room-")):
        return generate_synthetic_map(name, seed=seed)
    raise FileNotFoundError(
        f"Missing {path}. Download the MovingAI map into data/movingai/ "
        "or use a built-in random-32-32-20 / room-32-32-4 map."
    )


def _quartiles(
    values: list[float],
) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    ordered = sorted(values)
    median = statistics.median(ordered)
    if len(ordered) == 1:
        return median, 0.0, 0.0
    mid = len(ordered) // 2
    lower = ordered[:mid]
    upper = ordered[mid:] if len(ordered) % 2 == 0 else ordered[mid + 1 :]
    q1 = statistics.median(lower)
    q3 = statistics.median(upper)
    return median, q1, q3


def _write_plots(summary_path: Path, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Plots require matplotlib and pandas; "
            "install project dependencies."
        ) from exc
    frame = pd.read_csv(summary_path)
    for map_name, subset in frame.groupby("map"):
        fig, ax = plt.subplots()
        for planner, group in subset.groupby("planner"):
            group = group.sort_values("n_agents")
            ax.plot(
                group["n_agents"], group["success_rate"],
                marker="o", label=planner,
            )
            ax.fill_between(
                group["n_agents"].to_numpy(),
                group["success_ci_low"].to_numpy(),
                group["success_ci_high"].to_numpy(), alpha=0.15,
            )
        ax.set(
            xlabel="Number of agents", ylabel="Success rate",
            ylim=(0, 1.02),
        )
        ax.set_title(f"Success rate vs agents — {map_name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{map_name}_success_rate.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots()
        for planner, group in subset.groupby("planner"):
            group = group.sort_values("n_agents")
            ax.plot(
                group["n_agents"], group["runtime_median_s"],
                marker="o", label=planner,
            )
        ax.set(
            xlabel="Number of agents", ylabel="Median runtime (s)",
            yscale="log",
        )
        ax.set_title(f"Median runtime vs agents — {map_name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{map_name}_runtime.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots()
        for planner, group in subset.groupby("planner"):
            group = group.sort_values("n_agents")
            ax.plot(
                group["n_agents"], group["ratio_median"],
                marker="o", label=planner,
            )
        ax.set(xlabel="Number of agents", ylabel="Cost / lower bound")
        ax.set_title(f"Cost lower-bound ratio vs agents — {map_name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{map_name}_cost_ratio.png", dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maps", nargs="+",
        default=["random-32-32-20", "room-32-32-4"],
    )
    parser.add_argument(
        "--agents", nargs="+", type=int,
        default=[10, 20, 40, 60, 80, 100],
    )
    parser.add_argument("--instances", type=int, default=25)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--planners", nargs="+", choices=sorted(PLANNERS),
        default=list(PLANNERS),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results/scaling")
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke-test with 2 instances and small agent counts",
    )
    args = parser.parse_args()
    if args.quick:
        args.instances = 2
        args.agents = [4, 8]
        args.maps = [args.maps[0]]
        args.timeout = min(args.timeout, 5.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, Any]] = []
    definitions: dict[str, Any] = {"seed": args.seed, "instances": []}
    map_cache: dict[str, Warehouse] = {}
    for map_index, map_name in enumerate(args.maps):
        map_cache[map_name] = _load_named_map(map_name, args.seed + map_index)
        warehouse = map_cache[map_name]
        for n_agents in args.agents:
            seed = args.seed + map_index * 100000 + n_agents * 100
            instance_sets = generate_instances(
                warehouse, n_agents, args.instances, seed
            )
            for instance_index, agents in enumerate(instance_sets):
                instance_key = f"{map_name}:{n_agents}:{instance_index}"
                definitions["instances"].append({
                    "key": instance_key,
                    "map": map_name,
                    "rows": warehouse.rows,
                    "cols": warehouse.cols,
                    "obstacles": sorted(
                        [list(p) for p in warehouse.obstacles]
                    ),
                    "agents": [
                        {
                            "agent_id": a.agent_id,
                            "start": a.start,
                            "goal": a.goal,
                        }
                        for a in agents
                    ],
                })
                for planner in args.planners:
                    result = run_with_timeout(
                        planner, warehouse, agents,
                        args.window_size, args.timeout,
                    )
                    raw_rows.append({
                        "map": map_name, "n_agents": n_agents,
                        "instance_index": instance_index, "seed": seed,
                        "planner": planner, "window_size": args.window_size,
                        **result,
                    })
                    print(
                        f"{map_name} agents={n_agents} "
                        f"instance={instance_index + 1}/{args.instances} "
                        f"planner={planner} success={result['success']}"
                    )
    with (args.out_dir / "instances.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(definitions, stream, indent=2)
    raw_path = args.out_dir / "raw_results.csv"
    columns = sorted({key for row in raw_rows for key in row})
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(raw_rows)

    summary: list[dict[str, Any]] = []
    for map_name, n_agents, planner, group_iter in _group_rows(raw_rows):
        group = list(group_iter)
        successes = sum(bool(row["success"]) for row in group)
        lo, hi = wilson_interval(successes, len(group))
        ok = [row for row in group if row["success"]]
        row: dict[str, Any] = {
            "map": map_name, "n_agents": n_agents, "planner": planner,
            "n": len(group), "successes": successes,
            "success_rate": successes / len(group),
            "success_ci_low": lo, "success_ci_high": hi,
        }
        for source, prefix in (
            ("runtime_s", "runtime"), ("sum_of_costs", "cost"),
            ("makespan", "makespan"), ("lower_bound_ratio", "ratio"),
        ):
            values = [
                float(r[source]) for r in ok if r.get(source) is not None
            ]
            median, q1, q3 = _quartiles(values)
            row[f"{prefix}_n"] = len(values)
            median_key = (
                f"{prefix}_median" if prefix != "runtime"
                else "runtime_median_s"
            )
            row[median_key] = median
            row[f"{prefix}_q1"] = q1
            row[f"{prefix}_q3"] = q3
            row[f"{prefix}_iqr"] = None if q1 is None else q3 - q1
        summary.append(row)
    summary_path = args.out_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=sorted({k for r in summary for k in r})
        )
        writer.writeheader()
        writer.writerows(summary)
    _write_plots(summary_path, args.out_dir)
    print(f"Wrote {raw_path}, {summary_path}, instances.json and plots.")


def _group_rows(rows: list[dict[str, Any]]):
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["map"]), int(row["n_agents"]), str(row["planner"]))
        grouped.setdefault(key, []).append(row)
    return [
        (key[0], key[1], key[2], values)
        for key, values in grouped.items()
    ]


if __name__ == "__main__":
    # Windows multiprocessing requires an import-safe entry point.
    mp.freeze_support()
    main()
