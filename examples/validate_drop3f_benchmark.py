
"""Validate integrity of the Drop 3F v4 benchmark results."""

import csv
import math
from pathlib import Path

INPUT = Path("results/drop3f_v4/multi_scenario_comparison.csv")

EXPECTED_WEIGHTS = {0.0, 1.0, 2.0, 5.0, 10.0}
PLANNERS = {"standard_astar", "risk_aware_astar"}
TOLERANCE = 1e-8


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def main() -> None:
    with INPUT.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No benchmark rows found in {INPUT}")

    required_columns = {
        "scenario",
        "planner",
        "risk_weight",
        "found",
        "moves",
        "cumulative_risk",
        "objective_cost",
        "planning_time_ms",
    }
    actual_columns = set(rows[0])
    missing = required_columns - actual_columns
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    records = {}
    scenarios = set()

    for row in rows:
        scenario = row["scenario"]
        planner = row["planner"]
        weight = float(row["risk_weight"])
        key = (scenario, weight, planner)

        if key in records:
            raise ValueError(f"Duplicate benchmark record: {key}")

        if planner not in PLANNERS:
            raise ValueError(f"Unexpected planner: {planner}")

        if weight not in EXPECTED_WEIGHTS:
            raise ValueError(f"Unexpected risk weight: {weight}")

        if row["found"] != "True":
            raise AssertionError(f"Path not found: {key}")

        moves = int(row["moves"])
        risk = float(row["cumulative_risk"])
        cost = float(row["objective_cost"])
        planning_time = float(row["planning_time_ms"])

        if moves < 0 or risk < 0 or planning_time < 0:
            raise AssertionError(f"Negative metric: {key}")

        if not all(math.isfinite(v) for v in (risk, cost, planning_time)):
            raise AssertionError(f"Non-finite metric: {key}")

        if not close(cost, moves + weight * risk):
            raise AssertionError(
                f"Objective mismatch for {key}: "
                f"reported={cost}, expected={moves + weight * risk}"
            )

        records[key] = row
        scenarios.add(scenario)

    expected_count = len(scenarios) * len(EXPECTED_WEIGHTS) * len(PLANNERS)
    if len(rows) != expected_count:
        raise AssertionError(
            f"Expected {expected_count} rows, found {len(rows)}"
        )

    for scenario in scenarios:
        for weight in EXPECTED_WEIGHTS:
            for planner in PLANNERS:
                key = (scenario, weight, planner)
                if key not in records:
                    raise AssertionError(f"Missing benchmark record: {key}")

        baseline = records[(scenario, 0.0, "standard_astar")]
        aware_zero = records[(scenario, 0.0, "risk_aware_astar")]

        if int(baseline["moves"]) != int(aware_zero["moves"]):
            raise AssertionError(
                f"Weight-zero move mismatch for {scenario}"
            )

        if not close(
            float(baseline["objective_cost"]),
            float(aware_zero["objective_cost"]),
        ):
            raise AssertionError(
                f"Weight-zero objective mismatch for {scenario}"
            )

    print("Drop 3F benchmark integrity checks passed.")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Risk weights: {sorted(EXPECTED_WEIGHTS)}")
    print(f"Planner runs validated: {len(rows)}")
    print("Objective-cost formula: validated")
    print("Weight-zero movement and cost checks: passed")


if __name__ == "__main__":
    main()
