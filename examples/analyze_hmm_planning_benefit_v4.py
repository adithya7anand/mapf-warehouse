
from __future__ import annotations

import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

INPUT_PATH = Path(
    "results/hmm_planning_benefit_v4/paired_seed_comparison.csv"
)
OUTPUT_PATH = Path(
    "results/hmm_planning_benefit_v4/statistical_analysis.txt"
)

RISK_WEIGHTS = [0.0, 1.0, 2.0, 5.0, 10.0]
T_CRITICAL_DF_29 = 2.045  # Approximate two-sided 95% t critical value.


def main() -> None:
    with INPUT_PATH.open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No paired results found in {INPUT_PATH}")

    summary = [
        "V4.1 — STATISTICAL ANALYSIS",
        f"Input: {INPUT_PATH}",
        f"Paired records loaded: {len(rows)}",
        "Negative congestion-rate difference means HMM-risk A* improved.",
        "Confidence intervals use a paired t approximation.",
        "",
        (
            "weight,n,mean_rate_difference,sd_rate_difference,"
            "ci95_lower,ci95_upper,improved,tied,worsened,"
            "mean_extra_moves,mean_congested_count_difference"
        ),
    ]

    for weight in RISK_WEIGHTS:
        subset = [
            row for row in rows
            if float(row["risk_weight"]) == weight
        ]

        differences = [
            float(row["rate_difference_hmm_minus_standard"])
            for row in subset
        ]
        move_differences = [
            int(row["hmm_moves"]) - int(row["standard_moves"])
            for row in subset
        ]
        count_differences = [
            int(row["congested_difference_hmm_minus_standard"])
            for row in subset
        ]

        n = len(differences)
        if n == 0:
            continue

        avg = mean(differences)
        sd = stdev(differences) if n > 1 else 0.0
        margin = (
            T_CRITICAL_DF_29 * sd / sqrt(n)
            if n > 1 else 0.0
        )

        improved = sum(value < 0 for value in differences)
        tied = sum(value == 0 for value in differences)
        worsened = sum(value > 0 for value in differences)

        summary.append(
            f"{weight:.1f},{n},{avg:.6f},{sd:.6f},"
            f"{avg - margin:.6f},{avg + margin:.6f},"
            f"{improved},{tied},{worsened},"
            f"{mean(move_differences):.3f},"
            f"{mean(count_differences):.3f}"
        )

    summary.extend([
        "",
        "INTERPRETATION GUIDE",
        "Negative rate difference favours HMM-risk A*.",
        (
            "A 95% confidence interval excluding zero indicates evidence "
            "of a non-zero mean paired difference under this analysis."
        ),
        "Improved/tied/worsened counts describe individual seeds.",
        "Mean extra moves compares HMM-risk A* against standard A*.",
        (
            "Negative congested-count difference means fewer congested "
            "destinations in absolute terms."
        ),
        "",
        "LIMITATIONS",
        "Results come from a synthetic model and 30 seeds.",
        "The confidence intervals assume independent paired seed results.",
        "Risk weights are compared on the same seed timelines.",
        "This is not real-world warehouse validation.",
        (
            "The analysis does not account for multiple comparisons across "
            "five risk weights."
        ),
    ])

    OUTPUT_PATH.write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    print("\n".join(summary))
    print(f"\nAnalysis saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
