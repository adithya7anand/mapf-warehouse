
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------
# Paths: read the existing benchmark; write new files
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "mapf_planner_benchmark_multi_scenario.csv"
OUTPUT_DIR = BASE_DIR / "benchmark_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with INPUT_CSV.open(newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError(f"No benchmark results found in {INPUT_CSV}")

required_columns = {
    "scenario",
    "planner",
    "runs",
    "success_runs",
    "success_rate_pct",
    "avg_runtime_s",
    "avg_total_moves_successful",
    "avg_makespan_successful",
}

missing = required_columns - set(rows[0])
if missing:
    raise ValueError(f"Missing CSV columns: {sorted(missing)}")

scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
planners = list(dict.fromkeys(row["planner"] for row in rows))


def number(row, column):
    value = row[column].strip()
    return float(value) if value else None


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close()


# --------------------------------------------------
# 1. Overall planner summary across all scenarios
# --------------------------------------------------
summary = []

for planner in planners:
    planner_rows = [r for r in rows if r["planner"] == planner]

    total_runs = sum(int(r["runs"]) for r in planner_rows)
    successful_runs = sum(int(r["success_runs"]) for r in planner_rows)

    runtimes_ms = [
        number(r, "avg_runtime_s") * 1000
        for r in planner_rows
    ]

    successful_moves = [
        number(r, "avg_total_moves_successful")
        for r in planner_rows
        if number(r, "avg_total_moves_successful") is not None
    ]

    successful_makespans = [
        number(r, "avg_makespan_successful")
        for r in planner_rows
        if number(r, "avg_makespan_successful") is not None
    ]

    summary.append({
        "planner": planner,
        "scenarios": len(planner_rows),
        "total_runs": total_runs,
        "successful_runs": successful_runs,
        "overall_success_rate_pct": (
            100 * successful_runs / total_runs if total_runs else 0
        ),
        "mean_scenario_runtime_ms": (
            sum(runtimes_ms) / len(runtimes_ms) if runtimes_ms else None
        ),
        "mean_moves_across_successful_scenarios": (
            sum(successful_moves) / len(successful_moves)
            if successful_moves else None
        ),
        "mean_makespan_across_successful_scenarios": (
            sum(successful_makespans) / len(successful_makespans)
            if successful_makespans else None
        ),
    })

summary_path = OUTPUT_DIR / "planner_summary.csv"

with summary_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)


# --------------------------------------------------
# 2. Success-rate heatmap
# --------------------------------------------------
success_matrix = []

for planner in planners:
    values = []
    for scenario in scenarios:
        matching = [
            r for r in rows
            if r["planner"] == planner and r["scenario"] == scenario
        ]
        values.append(
            float(matching[0]["success_rate_pct"]) if matching else float("nan")
        )
    success_matrix.append(values)

fig, ax = plt.subplots(figsize=(10, 5.5))
image = ax.imshow(success_matrix, vmin=0, vmax=100, aspect="auto",
                  cmap="RdYlGn")

ax.set_xticks(range(len(scenarios)), scenarios, rotation=25, ha="right")
ax.set_yticks(range(len(planners)), planners)
ax.set_title("MAPF Planner Success Rate by Scenario")
ax.set_xlabel("Warehouse scenario")
ax.set_ylabel("Planner")

for i, planner in enumerate(planners):
    for j, scenario in enumerate(scenarios):
        value = success_matrix[i][j]
        ax.text(j, i, f"{value:.0f}%", ha="center", va="center",
                color="black", fontsize=9)

fig.colorbar(image, ax=ax, label="Successful runs (%)")
save_chart("success_rate_heatmap.png")


# --------------------------------------------------
# 3. Runtime comparison, logarithmic scale
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
x_positions = list(range(len(scenarios)))
bar_width = 0.8 / len(planners)

for index, planner in enumerate(planners):
    values = []
    for scenario in scenarios:
        matching = [
            r for r in rows
            if r["planner"] == planner and r["scenario"] == scenario
        ]
        values.append(float(matching[0]["avg_runtime_s"]) * 1000)

    offsets = [
        x + (index - (len(planners) - 1) / 2) * bar_width
        for x in x_positions
    ]

    ax.bar(offsets, values, width=bar_width, label=planner)

ax.set_yscale("log")
ax.set_xticks(x_positions, scenarios)
ax.set_ylabel("Average runtime (milliseconds, log scale)")
ax.set_title("Runtime by Planner and Scenario")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.grid(axis="y", which="both", alpha=0.25)
save_chart("runtime_comparison.png")


# --------------------------------------------------
# 4. Path cost: total moves
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

for index, planner in enumerate(planners):
    values = []
    for scenario in scenarios:
        matching = [
            r for r in rows
            if r["planner"] == planner and r["scenario"] == scenario
        ]
        value = (
            number(matching[0], "avg_total_moves_successful")
            if matching else None
        )
        values.append(value)

    plot_values = [
        float("nan") if value is None else value
        for value in values
    ]
    ax.plot(range(len(scenarios)), plot_values, marker="o", label=planner)

ax.set_xticks(range(len(scenarios)), scenarios)
ax.set_ylabel("Average total moves (successful runs)")
ax.set_title("Solution Path Cost by Scenario")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.grid(alpha=0.3)
save_chart("path_cost_comparison.png")


# --------------------------------------------------
# 5. Makespan comparison
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

for planner in planners:
    values = []

    for scenario in scenarios:
        matching = [
            r for r in rows
            if r["planner"] == planner and r["scenario"] == scenario
        ]
        value = (
            number(matching[0], "avg_makespan_successful")
            if matching else None
        )
        values.append(value)

    plot_values = [
        float("nan") if value is None else value
        for value in values
    ]
    ax.plot(range(len(scenarios)), plot_values, marker="o", label=planner)

ax.set_xticks(range(len(scenarios)), scenarios)
ax.set_ylabel("Average makespan (successful runs)")
ax.set_title("Makespan by Planner and Scenario")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
ax.grid(alpha=0.3)
save_chart("makespan_comparison.png")


# --------------------------------------------------
# 6. Print a concise report
# --------------------------------------------------
print("\nMAPF BENCHMARK ANALYSIS")
print("=" * 65)
print(f"Input file: {INPUT_CSV.name}")
print(f"Scenario summaries: {len(rows)}")
print(f"Total executions: {sum(int(r['runs']) for r in rows)}")
print(f"Scenarios: {len(scenarios)}")
print(f"Planners: {len(planners)}")

print("\nOVERALL SUCCESS RATE")
for item in sorted(
    summary, key=lambda x: x["overall_success_rate_pct"], reverse=True
):
    print(
        f"{item['planner']:<32} "
        f"{item['successful_runs']:>2}/{item['total_runs']:<2} "
        f"({item['overall_success_rate_pct']:.1f}%)"
    )

print("\nOUTPUT FILES")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"  {path.name}")

print("\nNote: runtime and quality averages across scenarios are descriptive.")
print("Scenarios differ in size and difficulty; do not treat these averages")
print("as a controlled, universal ranking of the algorithms.")
