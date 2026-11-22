"""Reproduce the Pure WHCA* deadlock observed in stress_001.

Run from the project root:
    uv run python .\\examples\\reproduce_whca_stress_001.py

Requires mapf_whca_stress_scenarios.json in the same examples directory.
This is a diagnostic script; it does not modify planner code or benchmark CSVs.
"""

from __future__ import annotations

import json
from pathlib import Path

from mapf_warehouse.algorithms.pure_whca_star import pure_whca_star
from mapf_warehouse.models import Agent, Warehouse


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    scenario_file = script_dir / "mapf_whca_stress_scenarios.json"

    if not scenario_file.exists():
        raise FileNotFoundError(
            f"Scenario file not found: {scenario_file}\n"
            "Copy mapf_whca_stress_scenarios.json into the examples directory."
        )

    data = json.loads(scenario_file.read_text(encoding="utf-8"))
    scenario = next(
        (item for item in data["scenarios"] if item["scenario"] == "stress_001"),
        None,
    )
    if scenario is None:
        raise ValueError("stress_001 was not found in the scenario JSON.")

    warehouse = Warehouse(
        scenario["rows"],
        scenario["cols"],
        {tuple(position) for position in scenario["obstacles"]},
    )
    agents = [
        Agent(
            item["agent_id"],
            tuple(item["start"]),
            tuple(item["goal"]),
        )
        for item in scenario["agents"]
    ]

    print(
        f"Reproducing {scenario['scenario']}: "
        f"{warehouse.rows}x{warehouse.cols}, "
        f"{len(agents)} agents, {len(warehouse.obstacles)} obstacles"
    )
    print(f"Starts/goals loaded from: {scenario_file}")
    print()

    for window_size in (10, 15, 20, 30):
        paths = pure_whca_star(
            warehouse,
            agents,
            window_size=window_size,
        )
        if paths is None:
            print(f"window={window_size:2d}: FAILED (planner returned None)")
        else:
            total_steps = sum(max(0, len(path) - 1) for path in paths.values())
            print(
                f"window={window_size:2d}: SUCCESS "
                f"(agents={len(paths)}, total_path_steps={total_steps})"
            )


if __name__ == "__main__":
    main()
