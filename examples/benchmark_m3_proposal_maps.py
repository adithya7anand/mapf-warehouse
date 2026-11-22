"""Reproducible M3 benchmark for user-supplied proposal MovingAI maps.

Example:
    python examples/benchmark_m3_proposal_maps.py \
        --case warehouse_a data/movingai/warehouse_a.map \
        data/movingai/warehouse_a-even-1.scen \
        --agents 5 --instances 3 --window-sizes 8 16 \
        --commit-steps 2 4 --ecbs-weights 1.2 1.5

The script never downloads inputs or overwrites a file unless the caller
explicitly selects the same output path.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.benchmarks.movingai import (
    agents_from_scenarios,
    load_map,
    load_scenarios,
)
from mapf_warehouse.models import Agent, Position, Warehouse

Planner = Callable[..., dict[str, list[Position]] | None]


def validate_paths(
    paths: dict[str, list[Position]] | None,
    warehouse: Warehouse,
    agents: list[Agent],
) -> str | None:
    """Return a failure explanation or None for valid conflict-free paths."""
    if paths is None:
        return "planner returned no solution"
    if set(paths) != {agent.agent_id for agent in agents}:
        return "planner returned a different agent set"
    for agent in agents:
        path = paths[agent.agent_id]
        if not path or path[0] != agent.start or path[-1] != agent.goal:
            return f"invalid endpoints for {agent.agent_id}"
        for position in path:
            if not warehouse.is_valid(position):
                return f"invalid or blocked cell {position}"
        if any(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) not in (0, 1)
            for a, b in pairwise(path)
        ):
            return f"illegal move in {agent.agent_id} path"
    if detect_conflicts(paths):
        return "vertex or edge-swap conflict"
    return None


def run_rolling(
    warehouse: Warehouse,
    agents: list[Agent],
    *,
    planner: str,
    window_size: int,
    commit_steps: int,
    ecbs_weight: float,
    ecbs_max_high_level_nodes: int,
    risk_weight: float,
    risk_field: dict[tuple[Position, int], float],
) -> dict[str, list[Position]] | None:
    """Execute simulated commit prefixes, replanning from their endpoints."""
    current = {agent.agent_id: agent.start for agent in agents}
    complete = {agent.agent_id: [agent.start] for agent in agents}
    max_windows = warehouse.rows * warehouse.cols * 4
    seen_configurations: set[tuple[Position, ...]] = set()

    for _ in range(max_windows):
        if all(current[a.agent_id] == a.goal for a in agents):
            return complete
        configuration = tuple(current[a.agent_id] for a in agents)
        if configuration in seen_configurations:
            return None
        seen_configurations.add(configuration)
        active = [Agent(a.agent_id, current[a.agent_id], a.goal) for a in agents]
        risk_at = (
            lambda position, timestep: risk_field.get(
                (position, timestep), risk_field.get((position, 1), 0.0)
            )
        ) if risk_weight else None
        plan = plan_whca_window(
            warehouse,
            active,
            window_size=window_size,
            commit_steps=commit_steps,
            planner=planner,  # type: ignore[arg-type]
            ecbs_weight=ecbs_weight,
            ecbs_max_high_level_nodes=ecbs_max_high_level_nodes,
            risk_at=risk_at,
            risk_weight=risk_weight,
        )
        if plan is None:
            return None
        for agent in agents:
            segment = plan.committed_paths[agent.agent_id]
            complete[agent.agent_id].extend(segment[1:])
            current[agent.agent_id] = segment[-1]
    return None


def measure(
    planner_name: str,
    run: Callable[[], dict[str, list[Position]] | None],
    warehouse: Warehouse,
    agents: list[Agent],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    error: str | None = None
    try:
        paths = run()
    except Exception as exc:  # noqa: BLE001 - record planner failures as rows.
        paths = None
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - started
    validation = validate_paths(paths, warehouse, agents)
    success = validation is None
    arrivals: dict[str, int] = {}
    if success and paths is not None:
        arrivals = {
            a.agent_id: next(
                t for t, position in enumerate(paths[a.agent_id])
                if position == a.goal
            )
            for a in agents
        }
    return {
        **metadata,
        "planner": planner_name,
        "success": int(success),
        "runtime_s": runtime,
        "sum_of_costs": sum(arrivals.values()) if success else None,
        "makespan": max(arrivals.values()) if success else None,
        "physical_moves": (
            sum(
                a != b
                for path in paths.values()
                for a, b in pairwise(path)
            )
            if success and paths is not None else None
        ),
        "failure_reason": "" if success else (error or validation or "unknown"),
    }


def case_instances(
    warehouse: Warehouse,
    scenario_path: Path,
    n_agents: int,
    n_instances: int,
) -> list[list[Agent]]:
    """Use deterministic, non-overlapping chunks of valid MovingAI scenario rows."""
    rows = load_scenarios(scenario_path)
    # Filter invalid/disconnected pairs once. The same order is retained across runs.
    candidates: list[dict[str, object]] = []
    for row in rows:
        try:
            selected = agents_from_scenarios([row], 1, warehouse=warehouse)
        except ValueError:
            continue
        if selected:
            candidates.append(row)
    required = n_agents * n_instances
    if len(candidates) < required:
        raise ValueError(
            f"{scenario_path} has {len(candidates)} valid pairs; "
            f"{required} are required for {n_instances} instances of "
            f"{n_agents} agents."
        )
    instances = []
    for instance_i in range(n_instances):
        rows_i = candidates[instance_i * n_agents:(instance_i + 1) * n_agents]
        agents = [
            Agent(f"R{index + 1}", row["start"], row["goal"])
            for index, row in enumerate(rows_i)
        ]
        instances.append(agents)
    return instances


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", nargs=3, action="append", metavar=("NAME", "MAP", "SCEN"),
        help="MovingAI case; may be supplied more than once.",
    )
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--instances", type=int, default=3)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--commit-steps", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--ecbs-weights", type=float, nargs="+", default=[1.2, 1.5])
    parser.add_argument("--risk-weights", type=float, nargs="+", default=[0.0])
    parser.add_argument(
        "--risk-case", nargs=2, action="append", metavar=("NAME", "CSV"),
        help="Optional time-indexed risk CSV with row,col,timestep,risk columns.",
    )
    parser.add_argument("--cbs-max-agents", type=int, default=3)
    parser.add_argument("--max-high-level-nodes", type=int, default=250)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/m3_d5_proposal_maps/benchmark.csv"),
    )
    args = parser.parse_args()
    if not args.case:
        parser.error("provide the proposal's MovingAI files using --case NAME MAP SCEN")
    if (
        args.agents < 1 or args.instances < 1 or args.cbs_max_agents < 0
        or args.max_high_level_nodes < 1
    ):
        parser.error(
            "agents and instances must be positive; node cap positive; "
            "cbs-max-agents non-negative"
        )
    if any(w <= 0 for w in args.window_sizes):
        parser.error("all window sizes must be positive")
    if any(h <= 0 for h in args.commit_steps):
        parser.error("all commit steps must be positive")
    if any(h > w for h in args.commit_steps for w in args.window_sizes):
        parser.error("commit steps must not exceed any configured window size")
    if any(not math.isfinite(weight) or weight < 1.0 for weight in args.ecbs_weights):
        parser.error("all ECBS weights must be finite and at least 1")
    if any(not math.isfinite(beta) or beta < 0 for beta in args.risk_weights):
        parser.error("all risk weights must be finite and non-negative")
    risk_by_case: dict[str, dict[tuple[Position, int], float]] = {}
    for case_name, risk_path_text in args.risk_case or []:
        field: dict[tuple[Position, int], float] = {}
        with Path(risk_path_text).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                position = (int(row["row"]), int(row["col"]))
                timestep = int(row["timestep"])
                risk = float(row["risk"])
                if timestep < 1 or not 0.0 <= risk <= 1.0:
                    parser.error(f"invalid timestep or risk in {risk_path_text}")
                field[(position, timestep)] = risk
        risk_by_case[case_name] = field

    records: list[dict[str, Any]] = []
    for case_name, map_text, scen_text in args.case:
        if any(beta > 0 for beta in args.risk_weights) and case_name not in risk_by_case:
            parser.error(
                f"positive risk weights require --risk-case {case_name} FILE"
            )
        map_path, scen_path = Path(map_text), Path(scen_text)
        warehouse = load_map(map_path)
        instances = case_instances(warehouse, scen_path, args.agents, args.instances)
        print(
            f"{case_name}: {warehouse.rows}x{warehouse.cols}, "
            f"{len(warehouse.obstacles)} blocked cells, "
            f"{len(instances)} instances x {args.agents} agents"
        )
        for instance_i, agents in enumerate(instances):
            base = {
                "case": case_name,
                "map_file": map_path.name,
                "scenario_file": scen_path.name,
                "instance": instance_i,
                "agents": len(agents),
                "window_size": None,
                "commit_steps": None,
                "ecbs_weight": None,
                "risk_weight": None,
            }
            records.append(measure(
                "CA* / prioritized planning",
                partial(prioritized_planning, warehouse, agents),
                warehouse, agents, base,
            ))
            if args.agents <= args.cbs_max_agents:
                records.append(measure(
                    "CBS reference",
                    partial(
                        cbs, warehouse, agents,
                        max_high_level_nodes=args.max_high_level_nodes,
                    ),
                    warehouse, agents, base,
                ))
            for weight in args.ecbs_weights:
                records.append(measure(
                    f"ECBS full-trip w={weight:g}",
                    partial(
                        ecbs, warehouse, agents, weight=weight,
                        max_high_level_nodes=args.max_high_level_nodes,
                    ),
                    warehouse, agents, {**base, "ecbs_weight": weight},
                ))
            for planner in ("whca_star", "ecbs"):
                for window_size in args.window_sizes:
                    for commit_steps in args.commit_steps:
                        if commit_steps > window_size:
                            continue
                        for weight in (
                            args.ecbs_weights if planner == "ecbs" else [1.0]
                        ):
                            for risk_weight in args.risk_weights:
                                label = (
                                    f"rolling {planner} w={window_size} "
                                    f"h={commit_steps}"
                                    + (f" ecbs={weight:g}" if planner == "ecbs" else "")
                                    + f" beta={risk_weight:g}"
                                )
                                params = {
                                    **base,
                                    "window_size": window_size,
                                    "commit_steps": commit_steps,
                                    "ecbs_weight": weight if planner == "ecbs" else None,
                                    "risk_weight": risk_weight,
                                }
                                records.append(measure(
                                    label,
                                    partial(
                                        run_rolling, warehouse, agents,
                                        planner=planner,
                                        window_size=window_size,
                                        commit_steps=commit_steps,
                                        ecbs_weight=weight,
                                        ecbs_max_high_level_nodes=args.max_high_level_nodes,
                                        risk_weight=risk_weight,
                                        risk_field=risk_by_case.get(case_name, {}),
                                    ),
                                    warehouse, agents, params,
                                ))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary_path = args.output.with_name(args.output.stem + "_summary.txt")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault((record["case"], record["planner"]), []).append(record)
    lines = [
        "M3-D5 MovingAI benchmark summary",
        f"Rows: {len(records)}",
        f"CBS is omitted above --cbs-max-agents; CBS/ECBS cap at {args.max_high_level_nodes} high-level expansions.",
        "Positive beta requires a per-case time-indexed risk CSV; missing time entries hold that cell's t=1 snapshot, or use zero if absent.",
        "",
    ]
    for (case_name, planner_name), group in groups.items():
        successes = sum(row["success"] for row in group)
        runtimes = [row["runtime_s"] for row in group]
        costs = [row["sum_of_costs"] for row in group if row["sum_of_costs"] is not None]
        lines.append(
            f"{case_name} | {planner_name}: success {successes}/{len(group)}, "
            f"median runtime {statistics.median(runtimes):.4f}s, "
            f"mean SOC {statistics.mean(costs):.2f}" if costs else
            f"{case_name} | {planner_name}: success {successes}/{len(group)}, "
            f"median runtime {statistics.median(runtimes):.4f}s, mean SOC N/A"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CSV: {args.output.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
