
import csv
from pathlib import Path
from statistics import mean, stdev

INPUT_FILE = Path(
    "results/hmm_planning_benefit_v5/dynamic_replanning_results.csv"
)
OUTPUT_DIR = Path("results/hmm_planning_benefit_v5")
SUMMARY_FILE = OUTPUT_DIR / "statistical_analysis.txt"
DETAIL_FILE = OUTPUT_DIR / "paired_differences.csv"

# Two-sided 95% Student-t critical value for 29 degrees of freedom.
T_CRITICAL_95_DF29 = 2.04523

BASELINE = "standard_astar"
COMPARISON = "hmm_risk_astar"

METRICS = {
    "congestion_rate": "Congestion rate",
    "congested_moves": "Congested moves",
    "planning_time_ms": "Planning time (ms)",
}


def confidence_interval(values):
    """Return mean, lower CI, and upper CI for paired differences."""
    n = len(values)
    average = mean(values)

    if n < 2:
        return average, float("nan"), float("nan")

    standard_error = stdev(values) / (n**0.5)

    if n == 30:
        critical = T_CRITICAL_95_DF29
    else:
        # This experiment is designed for 30 paired seeds.
        raise ValueError(
            f"Expected 30 paired seeds, found {n}. "
            "Update the t critical value for this sample size."
        )

    margin = critical * standard_error
    return average, average - margin, average + margin


def main():
    with INPUT_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    by_seed = {}
    for row in rows:
        seed = int(row["seed"])
        planner = row["planner"]
        by_seed.setdefault(seed, {})[planner] = row

    paired_rows = []
    for seed in sorted(by_seed):
        planners = by_seed[seed]

        if BASELINE not in planners or COMPARISON not in planners:
            raise ValueError(
                f"Seed {seed} is missing a required planner result."
            )

        baseline = planners[BASELINE]
        hmm = planners[COMPARISON]

        paired = {
            "seed": seed,
            "baseline_success": baseline["success"],
            "hmm_success": hmm["success"],
        }

        for metric in METRICS:
            paired[f"baseline_{metric}"] = float(baseline[metric])
            paired[f"hmm_{metric}"] = float(hmm[metric])
            paired[f"hmm_minus_baseline_{metric}"] = (
                float(hmm[metric]) - float(baseline[metric])
            )

        paired_rows.append(paired)

    if len(paired_rows) != 30:
        raise ValueError(
            f"Expected 30 paired seeds, found {len(paired_rows)}."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with DETAIL_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(paired_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(paired_rows)

    lines = [
        "HMM DYNAMIC REPLANNING V5.1",
        f"Baseline: {BASELINE}",
        f"Comparison: {COMPARISON}",
        f"Paired seeds: {len(paired_rows)}",
        "",
        "Difference convention: HMM-risk A* minus standard A*.",
        "For congestion and planning time, a negative difference favors HMM.",
        "A 95% paired-t confidence interval containing zero is inconclusive.",
        "",
    ]

    for metric, label in METRICS.items():
        differences = [
            row[f"hmm_minus_baseline_{metric}"]
            for row in paired_rows
        ]

        average, lower, upper = confidence_interval(differences)

        lines.extend([
            label,
            f"  Standard A* mean: {mean(row[f'baseline_{metric}'] for row in paired_rows):.6f}",
            f"  HMM-risk A* mean: {mean(row[f'hmm_{metric}'] for row in paired_rows):.6f}",
            f"  Mean paired difference: {average:.6f}",
            f"  95% confidence interval: [{lower:.6f}, {upper:.6f}]",
        ])

        if metric == "congestion_rate":
            improved = sum(value < 0 for value in differences)
            tied = sum(value == 0 for value in differences)
            worsened = sum(value > 0 for value in differences)

            lines.append(
                f"  Seeds improved / tied / worsened: "
                f"{improved} / {tied} / {worsened}"
            )

        lines.append("")

    success_count = sum(
        row["hmm_success"].strip().lower() == "true"
        for row in paired_rows
    )
    lines.append(
        f"HMM-risk A* successful episodes: {success_count}/30"
    )
    lines.append("")
    lines.append(
        "Caution: paired-t intervals assume independent seed-level "
        "differences and may be approximate for bounded congestion rates."
    )
    lines.append(
        "This is a synthetic, single-task experiment; results do not "
        "establish real-world warehouse performance."
    )

    report = "\n".join(lines)
    SUMMARY_FILE.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nDetailed paired data: {DETAIL_FILE}")
    print(f"Statistical report: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
