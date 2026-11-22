
import csv
import random
from pathlib import Path
from statistics import mean

INPUT_FILE = Path(
    "results/hmm_planning_benefit_v5/paired_differences.csv"
)
OUTPUT_FILE = Path(
    "results/hmm_planning_benefit_v5/robustness_analysis.txt"
)

BOOTSTRAP_ITERATIONS = 20_000
PERMUTATION_ITERATIONS = 100_000
RANDOM_SEED = 20261028


def percentile(sorted_values, probability):
    """Calculate a linearly interpolated percentile."""
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile from empty data.")

    index = (len(sorted_values) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = index - lower

    return (
        sorted_values[lower] * (1 - fraction)
        + sorted_values[upper] * fraction
    )


def main():
    rng = random.Random(RANDOM_SEED)

    with INPUT_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    differences = [
        float(row["hmm_minus_baseline_congestion_rate"])
        for row in rows
    ]

    if len(differences) != 30:
        raise ValueError(
            f"Expected 30 paired seeds; found {len(differences)}."
        )

    observed = mean(differences)

    # Paired bootstrap: resample seed-level differences with replacement.
    bootstrap_means = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        sample = [
            rng.choice(differences) for _ in range(len(differences))
        ]
        bootstrap_means.append(mean(sample))

    bootstrap_means.sort()
    ci_low = percentile(bootstrap_means, 0.025)
    ci_high = percentile(bootstrap_means, 0.975)

    # Paired sign-flip permutation test under the null of
    # exchangeability of the paired differences around zero.
    extreme_count = 0

    for _ in range(PERMUTATION_ITERATIONS):
        permuted_mean = mean(
            value if rng.random() < 0.5 else -value
            for value in differences
        )

        if abs(permuted_mean) >= abs(observed):
            extreme_count += 1

    # Add-one correction avoids reporting a zero Monte Carlo p-value.
    p_value = (
        (extreme_count + 1) / (PERMUTATION_ITERATIONS + 1)
    )

    improved = sum(value < 0 for value in differences)
    tied = sum(value == 0 for value in differences)
    worsened = sum(value > 0 for value in differences)

    lines = [
        "HMM DYNAMIC REPLANNING V5.2",
        f"Paired seeds: {len(differences)}",
        f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}",
        f"Permutation iterations: {PERMUTATION_ITERATIONS}",
        f"Random seed: {RANDOM_SEED}",
        "",
        "Metric: congestion rate",
        "Difference: HMM-risk A* minus standard A*.",
        "Negative values favor HMM-risk A*.",
        "",
        f"Observed mean paired difference: {observed:.6f}",
        (
            "Paired bootstrap 95% percentile CI: "
            f"[{ci_low:.6f}, {ci_high:.6f}]"
        ),
        f"Two-sided paired sign-flip permutation p-value: {p_value:.6f}",
        (
            "Seeds improved / tied / worsened: "
            f"{improved} / {tied} / {worsened}"
        ),
        "",
        "Interpretation guide:",
        "- A confidence interval entirely below zero supports a reduction.",
        (
            "- A small permutation p-value indicates evidence against the "
            "sign-flip null hypothesis."
        ),
        "- These methods rely on assumptions about the paired seed results.",
        "- Statistical significance does not establish generalizability.",
        "",
        "Limitations:",
        "Synthetic congestion, one warehouse layout, one start-goal task.",
        "Further scenarios are needed to assess generalizability.",
    ]

    report = "\n".join(lines)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(report + "\n", encoding="utf-8")

    print(report)
    print(f"\nSaved report: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
