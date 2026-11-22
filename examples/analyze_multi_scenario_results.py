
"""Analyze Drop 3F multi-scenario A* benchmark results."""

import csv
from pathlib import Path

INPUT = Path("results/drop3f_v4/multi_scenario_comparison.csv")
OUTPUT_DIR = Path("results/drop3f_v4")
OUTPUT = OUTPUT_DIR / "benchmark_analysis.txt"


def main():
    with INPUT.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No benchmark rows found in {INPUT}")

    scenarios = sorted({row["scenario"] for row in rows})
    weights = sorted({float(row["risk_weight"]) for row in rows})

    indexed = {
        (row["scenario"], float(row["risk_weight"]), row["planner"]): row
        for row in rows
    }

    lines = [
        "Drop 3F v4 — Automated Benchmark Analysis",
        "=" * 46,
        "Synthetic deterministic risk maps; not measured warehouse data.",
        f"Scenarios: {len(scenarios)}",
        f"Risk weights: {weights}",
        f"Planner runs: {len(rows)}",
        "",
        "Comparisons: standard A* versus risk-aware A*",
        "Risk reduction is relative to standard A* cumulative risk.",
        "",
    ]

    for scenario in scenarios:
        lines.append(scenario)

        for weight in weights:
            standard = indexed[(scenario, weight, "standard_astar")]
            aware = indexed[(scenario, weight, "risk_aware_astar")]

            if standard["found"] != "True" or aware["found"] != "True":
                lines.append(
                    f"  weight={weight:g}: "
                    f"standard_found={standard['found']}, "
                    f"risk_aware_found={aware['found']}"
                )
                continue

            std_moves = int(standard["moves"])
            aware_moves = int(aware["moves"])
            std_risk = float(standard["cumulative_risk"])
            aware_risk = float(aware["cumulative_risk"])
            std_cost = float(standard["objective_cost"])
            aware_cost = float(aware["objective_cost"])

            if std_risk > 0:
                risk_reduction = 100 * (std_risk - aware_risk) / std_risk
                risk_text = f"{risk_reduction:+.1f}%"
            elif aware_risk == 0:
                risk_text = "0.0%"
            else:
                risk_text = "undefined (baseline risk is zero)"

            if aware_cost < std_cost - 1e-9:
                outcome = "IMPROVED_OBJECTIVE"
            elif aware_cost > std_cost + 1e-9:
                outcome = "WORSE_OBJECTIVE"
            else:
                outcome = "MATCHED_OBJECTIVE"

            if aware_risk < std_risk - 1e-9:
                risk_outcome = "LOWER_RISK"
            elif aware_risk > std_risk + 1e-9:
                risk_outcome = "HIGHER_RISK"
            else:
                risk_outcome = "MATCHED_RISK"

            move_delta = aware_moves - std_moves

            lines.append(
                f"  weight={weight:g}: {outcome}, {risk_outcome}; "
                f"moves={std_moves}->{aware_moves} "
                f"(delta {move_delta:+d}); "
                f"risk={std_risk:.3f}->{aware_risk:.3f} "
                f"(reduction {risk_text}); "
                f"objective={std_cost:.3f}->{aware_cost:.3f}"
            )

        lines.append("")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Analyzed {len(rows)} planner runs across {len(scenarios)} scenarios.")
    print(f"Report saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
