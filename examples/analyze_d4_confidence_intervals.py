import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

INPUT_PATH = Path("results/hmm_planning_benefit_d4/paired_differences.csv")
OUTPUT_PATH = Path(
    "results/hmm_planning_benefit_d4/d4_confidence_intervals.csv"
)

groups = defaultdict(list)

with INPUT_PATH.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = (
            row["planner"],
            float(row["risk_weight"]),
            row["layout"],
            row["route"],
        )
        difference = float(
            row["rate_difference_candidate_minus_standard"]
        )
        groups[key].append(difference)

results = []

for (planner, weight, layout, route), values in sorted(groups.items()):
    n = len(values)
    avg = mean(values)
    sd = stdev(values) if n > 1 else 0.0

    # Approximate 95% CI using the t critical value for n=30.
    # For 29 degrees of freedom, t(0.975) is approximately 2.045.
    t_critical = 2.045 if n == 30 else 1.96
    margin = t_critical * sd / math.sqrt(n)

    results.append({
        "planner": planner,
        "risk_weight": weight,
        "layout": layout,
        "route": route,
        "n": n,
        "mean_difference": avg,
        "std_difference": sd,
        "ci95_lower": avg - margin,
        "ci95_upper": avg + margin,
        "improved": sum(v < 0 for v in values),
        "tied": sum(v == 0 for v in values),
        "worsened": sum(v > 0 for v in values),
        "ci_excludes_zero": (avg - margin > 0) or (avg + margin < 0),
    })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Saved: {OUTPUT_PATH}\n")

for row in results:
    print(
        f'{row["planner"]:16} | w={row["risk_weight"]:<3} | '
        f'{row["layout"]} | {row["route"]} | '
        f'n={row["n"]:2} | '
        f'mean={row["mean_difference"]:+.4f} | '
        f'95% CI=[{row["ci95_lower"]:+.4f}, '
        f'{row["ci95_upper"]:+.4f}] | '
        f'excludes zero={row["ci_excludes_zero"]}'
    )