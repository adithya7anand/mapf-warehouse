
import csv
from pathlib import Path

csv_path = (
    Path(__file__).parent
    / "mapf_planner_benchmark_multi_scenario.csv"
)

with csv_path.open(newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

print(f"Summary rows: {len(rows)}")
print(f"Total executions: {sum(int(row['runs']) for row in rows)}")
print()

print(
    f"{'Scenario':<14} {'Planner':<28} "
    f"{'Success':>8} {'Runtime ms':>12} "
    f"{'Moves':>8} {'Makespan':>10}"
)
print("-" * 88)

for row in rows:
    runtime_ms = float(row["avg_runtime_s"]) * 1000
    moves = row["avg_total_moves_successful"] or "-"
    makespan = row["avg_makespan_successful"] or "-"

    print(
        f"{row['scenario']:<14} "
        f"{row['planner']:<28} "
        f"{row['success_runs'] + '/' + row['runs']:>8} "
        f"{runtime_ms:>12.3f} "
        f"{moves:>8} {makespan:>10}"
    )
