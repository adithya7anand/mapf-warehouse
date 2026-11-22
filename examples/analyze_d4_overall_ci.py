import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

INPUT_PATH = Path("results/hmm_planning_benefit_d4/paired_differences.csv")
OUTPUT_PATH = Path("results/hmm_planning_benefit_d4/d4_overall_ci.csv")

groups = defaultdict(list)

with INPUT_PATH.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        if row["planner"] != "hmm_risk_astar":
            continue

        weight = float(row["risk_weight"])
        difference = float(
            row["rate_difference_candidate_minus_standard"]
        )
        groups[weight].append(difference)

results = []

for weight, values in sorted(groups.items()):
    n = len(values)
    avg = mean(values)
    sd = stdev(values)
    se = sd / math.sqrt(n)

    # Approximate 95% t critical value for n=180 (df=179).
    t_critical = 1.973
    margin = t_critical * se

    results.append({
        "planner": "hmm_risk_astar",
        "risk_weight": weight,
        "n": n,
        "mean_difference": avg,
        "std_difference": sd,
        "standard_error": se,
        "ci95_lower": avg - margin,
        "ci95_upper": avg + margin,
        "improved": sum(v < 0 for v in values),
        "tied": sum(v == 0 for v in values),
        "worsened": sum(v > 0 for v in values),
    })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Saved: {OUTPUT_PATH}\n")

for row in results:
    print(
        f'weight={row["risk_weight"]:<3} | n={row["n"]:3} | '
        f'mean={row["mean_difference"]:+.4f} | '
        f'95% CI=[{row["ci95_lower"]:+.4f}, '
        f'{row["ci95_upper"]:+.4f}] | '
        f'improved={row["improved"]} | '
        f'tied={row["tied"]} | '
        f'worsened={row["worsened"]}'
    )