
import csv
from pathlib import Path

base_dir = Path(__file__).resolve().parent
input_csv = base_dir / "mapf_planner_benchmark_multi_scenario.csv"
output_csv = base_dir / "benchmark_analysis" / "report_ready_comparison.csv"

output_csv.parent.mkdir(parents=True, exist_ok=True)

with input_csv.open(newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError(f"No rows found in {input_csv}")


def optional_float(row, field):
    value = row[field].strip()
    return float(value) if value else None


planners = list(dict.fromkeys(row["planner"] for row in rows))
report = []

for planner in planners:
    planner_rows = [row for row in rows if row["planner"] == planner]

    total_runs = sum(int(row["runs"]) for row in planner_rows)
    successful_runs = sum(int(row["success_runs"]) for row in planner_rows)

    runtimes_ms = [
        float(row["avg_runtime_s"]) * 1000
        for row in planner_rows
    ]

    moves = [
        value
        for row in planner_rows
        if (value := optional_float(row, "avg_total_moves_successful"))
        is not None
    ]

    makespans = [
        value
        for row in planner_rows
        if (value := optional_float(row, "avg_makespan_successful"))
        is not None
    ]

    report.append({
        "planner": planner,
        "scenarios_tested": len(planner_rows),
        "successful_runs": successful_runs,
        "total_runs": total_runs,
        "success_rate_pct": round(100 * successful_runs / total_runs, 2),
        "mean_scenario_runtime_ms": round(sum(runtimes_ms) / len(runtimes_ms), 3),
        "fastest_scenario_runtime_ms": round(min(runtimes_ms), 3),
        "slowest_scenario_runtime_ms": round(max(runtimes_ms), 3),
        "mean_moves_successful_scenarios": (
            round(sum(moves) / len(moves), 2) if moves else ""
        ),
        "mean_makespan_successful_scenarios": (
            round(sum(makespans) / len(makespans), 2) if makespans else ""
        ),
    })

fields = list(report[0].keys())

with output_csv.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(report)

print("MAPF REPORT-READY COMPARISON")
print("=" * 80)
print(f"Input:  {input_csv}")
print(f"Output: {output_csv}")
print(f"Planners: {len(report)}")
print()

print(
    f"{'Planner':<31} {'Success':>9} {'Mean ms':>10} "
    f"{'Moves':>10} {'Makespan':>10}"
)
print("-" * 80)

for row in sorted(
    report,
    key=lambda item: (
        -item["success_rate_pct"],
        item["mean_scenario_runtime_ms"],
    ),
):
    moves_text = str(row["mean_moves_successful_scenarios"] or "-")
    makespan_text = str(row["mean_makespan_successful_scenarios"] or "-")

    print(
        f"{row['planner']:<31} "
        f"{row['success_rate_pct']:>8.1f}% "
        f"{row['mean_scenario_runtime_ms']:>10.3f} "
        f"{moves_text:>10} {makespan_text:>10}"
    )

print("\nNote: mean runtime is averaged across scenario-level averages.")
print("Path cost and makespan averages include successful scenarios only.")
print("These descriptive averages are not controlled difficulty comparisons.")
