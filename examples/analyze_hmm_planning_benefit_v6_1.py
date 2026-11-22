
"""Analyze V6 results by scenario with seed-clustered uncertainty."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

INPUT_FILE = Path(
    "results/hmm_planning_benefit_v6/paired_differences.csv"
)
OUTPUT_DIR = Path("results/hmm_planning_benefit_v6")
BOOTSTRAP_ITERATIONS = 20_000
PERMUTATION_ITERATIONS = 100_000
RANDOM_SEED = 20261028
RISK_WEIGHTS = (1.0, 2.0, 5.0)


def percentile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated percentile."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile from empty data.")

    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def load_rows() -> list[dict[str, object]]:
    with INPUT_FILE.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    required = {
        "layout",
        "route",
        "seed",
        "risk_weight",
        "standard_success",
        "hmm_success",
        "standard_congestion_rate",
        "hmm_congestion_rate",
        "rate_difference_hmm_minus_standard",
        "planning_time_difference_ms",
    }

    if not rows:
        raise ValueError(f"No data found in {INPUT_FILE}")

    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns in input CSV: {sorted(missing)}")

    return rows


def cluster_bootstrap(
    seed_rows: dict[int, list[dict[str, object]]],
    weight: float,
    rng: random.Random,
) -> list[float]:
    """Resample seeds, retaining all scenario rows for each sampled seed."""
    seeds = sorted(seed_rows)
    if not seeds:
        raise ValueError("No seed clusters available.")

    bootstrap_means = []

    for _ in range(BOOTSTRAP_ITERATIONS):
        sampled_seeds = [
            rng.choice(seeds) for _ in range(len(seeds))
        ]
        sampled_differences = [
            float(row["rate_difference_hmm_minus_standard"])
            for seed in sampled_seeds
            for row in seed_rows[seed]
            if float(row["risk_weight"]) == weight
        ]
        bootstrap_means.append(mean(sampled_differences))

    return bootstrap_means


def cluster_sign_flip_test(
    seed_rows: dict[int, list[dict[str, object]]],
    weight: float,
    observed: float,
    rng: random.Random,
) -> float:
    """Flip all scenario differences together within each seed cluster."""
    seeds = sorted(seed_rows)
    cluster_differences = {
        seed: [
            float(row["rate_difference_hmm_minus_standard"])
            for row in seed_rows[seed]
            if float(row["risk_weight"]) == weight
        ]
        for seed in seeds
    }

    if any(not values for values in cluster_differences.values()):
        raise ValueError("At least one seed is missing a risk-weight result.")

    cluster_means = {
        seed: mean(values)
        for seed, values in cluster_differences.items()
    }

    extreme_count = 0

    for _ in range(PERMUTATION_ITERATIONS):
        permuted_mean = mean(
            value if rng.random() < 0.5 else -value
            for value in cluster_means.values()
        )

        if abs(permuted_mean) >= abs(observed):
            extreme_count += 1

    return (
        extreme_count + 1
    ) / (
        PERMUTATION_ITERATIONS + 1
    )


def main() -> None:
    rows = load_rows()
    rng = random.Random(RANDOM_SEED)

    # Each seed cluster retains all layouts and routes for that seed.
    seed_rows: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        row["seed"] = int(row["seed"])
        row["risk_weight"] = float(row["risk_weight"])
        row["rate_difference_hmm_minus_standard"] = float(
            row["rate_difference_hmm_minus_standard"]
        )
        row["planning_time_difference_ms"] = float(
            row["planning_time_difference_ms"]
        )
        seed_rows[int(row["seed"])].append(row)

    lines = [
        "V6.1 SCENARIO-LEVEL AND SEED-CLUSTERED ANALYSIS",
        f"Input: {INPUT_FILE}",
        f"Rows: {len(rows)}",
        f"Unique seed clusters: {len(seed_rows)}",
        f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}",
        f"Permutation iterations: {PERMUTATION_ITERATIONS}",
        f"Random seed: {RANDOM_SEED}",
        "Negative HMM-minus-standard differences favor HMM-risk A*.",
        "",
        "SCENARIO-LEVEL RESULTS",
        (
            "layout,route,weight,n,standard_mean_rate,"
            "hmm_mean_rate,mean_rate_difference,improved,tied,worsened"
        ),
    ]

    scenario_groups: dict[
        tuple[str, str, float], list[dict[str, object]]
    ] = defaultdict(list)

    for row in rows:
        key = (
            str(row["layout"]),
            str(row["route"]),
            float(row["risk_weight"]),
        )
        scenario_groups[key].append(row)

    for (layout, route, weight), subset in sorted(scenario_groups.items()):
        differences = [
            float(row["rate_difference_hmm_minus_standard"])
            for row in subset
        ]
        standard_rates = [
            float(row["standard_congestion_rate"])
            for row in subset
        ]
        hmm_rates = [
            float(row["hmm_congestion_rate"])
            for row in subset
        ]

        lines.append(
            f"{layout},{route},{weight:.1f},{len(subset)},"
            f"{mean(standard_rates):.6f},"
            f"{mean(hmm_rates):.6f},"
            f"{mean(differences):.6f},"
            f"{sum(value < 0 for value in differences)},"
            f"{sum(value == 0 for value in differences)},"
            f"{sum(value > 0 for value in differences)}"
        )

    lines.extend([
        "",
        "AGGREGATE PAIRED RESULTS WITH SEED-CLUSTERED UNCERTAINTY",
        (
            "weight,scenario_seed_rows,seed_clusters,mean_difference,"
            "bootstrap_ci95_low,bootstrap_ci95_high,"
            "cluster_sign_flip_p_value,improved,tied,worsened"
        ),
    ])

    for weight in RISK_WEIGHTS:
        subset = [
            row for row in rows
            if float(row["risk_weight"]) == weight
        ]
        differences = [
            float(row["rate_difference_hmm_minus_standard"])
            for row in subset
        ]
        observed = mean(differences)

        bootstrap_means = cluster_bootstrap(
            seed_rows,
            weight,
            rng,
        )
        ci_low = percentile(bootstrap_means, 0.025)
        ci_high = percentile(bootstrap_means, 0.975)

        p_value = cluster_sign_flip_test(
            seed_rows,
            weight,
            observed,
            rng,
        )

        lines.append(
            f"{weight:.1f},{len(subset)},{len(seed_rows)},"
            f"{observed:.6f},{ci_low:.6f},{ci_high:.6f},"
            f"{p_value:.6f},"
            f"{sum(value < 0 for value in differences)},"
            f"{sum(value == 0 for value in differences)},"
            f"{sum(value > 0 for value in differences)}"
        )

    lines.extend([
        "",
        "INTERPRETATION NOTES",
        "Bootstrap resamples seed clusters, preserving within-seed scenarios.",
        (
            "The sign-flip test flips each seed's mean difference as a unit; "
            "it assumes cluster-level sign symmetry under the null."
        ),
        (
            "The reported aggregate mean weights each scenario-seed row "
            "equally."
        ),
        (
            "Per-scenario rows show whether benefits are consistent across "
            "layouts and routes."
        ),
        (
            "Statistical evidence on these synthetic scenarios does not "
            "establish real-world warehouse performance."
        ),
    ])

    report_path = OUTPUT_DIR / "scenario_statistical_analysis_v6_1.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
