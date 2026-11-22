import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

INPUT_PATH = Path("results/hmm_planning_benefit_d4/paired_differences.csv")
OUTPUT_PATH = Path("results/hmm_planning_benefit_d4/d4_layout_route_robustness.csv")

groups = defaultdict(list)

with INPUT_PATH.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        key = (
            row["planner"],
            float(row["risk_weight"]),
            row["layout"],
            row["route"],
        )

        difference = float(row["rate_difference_candidate_minus_standard"])
        groups[key].append(difference)

results = []

for (planner, weight, layout, route), differences in sorted(groups.items()):
    results.append({
        "planner": planner,
        "risk_weight": weight,
        "layout": layout,
        "route": route,
        "n": len(differences),
        "mean_rate_difference": mean(differences),
        "std_rate_difference": stdev(differences) if len(differences) > 1 else 0.0,
        "improved": sum(value < 0 for value in differences),
        "tied": sum(value == 0 for value in differences),
        "worsened": sum(value > 0 for value in differences),
    })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Saved: {OUTPUT_PATH}")
print()

for row in results:
    print(
        f'{row["planner"]:8} | weight={row["risk_weight"]:<3} | '
        f'{row["layout"]} | {row["route"]} | '
        f'n={row["n"]:2} | '
        f'mean diff={row["mean_rate_difference"]:+.4f} | '
        f'improved={row["improved"]:2} | '
        f'tied={row["tied"]:2} | '
        f'worsened={row["worsened"]:2}'
    )