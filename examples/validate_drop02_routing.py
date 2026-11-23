"""Recheck CA* on all 110 historical D5 fleet/reference cases without overwriting them."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

from benchmark_m3_proposal_maps import validate_paths

from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.benchmarks.movingai import (
    connected_components,
    load_map,
    load_scenarios,
)
from mapf_warehouse.models import Agent

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "results/m3_d5_proposal_maps"
OUTPUT = ROOT / "results/drop02_routing"
SOURCES = ["broader_4_agents.csv", "broader_8_agents.csv", "broader_12_agents.csv",
           "c3_broader_cbs_reference.csv"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing evidence at {output}")
    maps = {}
    components = {}
    outcomes = []
    inputs = {}
    for source in SOURCES:
        with (HISTORICAL / source).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        inputs[HISTORICAL / source] = None
        for row in rows:
            if row["planner"] != "CA* / prioritized planning":
                continue
            map_file, scenario_file = row["map_file"], row["scenario_file"]
            if map_file not in maps:
                maps[map_file] = load_map(ROOT / "data/movingai" / map_file)
                components[map_file] = {
                    cell: i for i, cells in enumerate(connected_components(maps[map_file]))
                    for cell in cells
                }
            warehouse = maps[map_file]
            connected = components[map_file]
            scenario_path = ROOT / "data/movingai" / scenario_file
            inputs[scenario_path] = inputs[ROOT / "data/movingai" / map_file] = None
            # Match historical case_instances: connected valid rows in source order.
            valid = [r for r in load_scenarios(scenario_path)
                     if r["start"] in connected and r["goal"] in connected
                     and connected[r["start"]] == connected[r["goal"]]]
            count, instance = int(row["agents"]), int(row["instance"])
            selected = valid[count * instance:count * (instance + 1)]
            assert len(selected) == count
            agents = [Agent(f"R{i + 1}", r["start"], r["goal"])
                      for i, r in enumerate(selected)]
            started = perf_counter()
            paths = prioritized_planning(warehouse, agents)
            elapsed = perf_counter() - started
            failure = validate_paths(paths, warehouse, agents)
            outcomes.append({
                "source": source, "map": map_file, "scenario": scenario_file,
                "agents": count, "instance": instance,
                "previous_success": int(row["success"]),
                "previous_failure_reason": row["failure_reason"],
                "success": int(failure is None),
                "invalid_solution": int(paths is not None and failure is not None),
                "failure_reason": failure or "", "runtime_seconds": elapsed,
            })
    output.mkdir(parents=True)
    with (output / "ca_regression.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    source_files = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(),
                        ROOT / "examples/benchmark_m3_proposal_maps.py"]
    summary = {
        "purpose": "Drop 2 correctness regression, not final-paper performance evidence",
        "source_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in inputs},
        "cases": len(outcomes),
        "previous_successes": sum(r["previous_success"] for r in outcomes),
        "successes": sum(r["success"] for r in outcomes),
        "invalid_solutions": sum(r["invalid_solution"] for r in outcomes),
        "no_solution": sum(r["failure_reason"] == "planner returned no solution"
                           for r in outcomes),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "cases", "previous_successes", "successes", "invalid_solutions", "no_solution",
    )}, indent=2))
    if summary["invalid_solutions"]:
        raise SystemExit("CA* returned an invalid solution")


if __name__ == "__main__":
    main()
