import random
from pathlib import Path

from mapf_warehouse.probabilistic.baum_welch import fit_baum_welch
from mapf_warehouse.probabilistic.hmm import HMMModel

OUTPUT_DIR = Path("results/hmm_robustness_v2")
SEEDS = range(10)
SEQUENCE_COUNT = 300
SEQUENCE_LENGTH = 100

TRUE_MODEL = HMMModel(
    initial=(0.70, 0.20, 0.10),
    transition=(
        (0.80, 0.17, 0.03),
        (0.20, 0.65, 0.15),
        (0.10, 0.25, 0.65),
    ),
    emission=(
        (0.85, 0.12, 0.03),
        (0.15, 0.70, 0.15),
        (0.05, 0.15, 0.80),
    ),
)


def sample_index(probabilities, rng):
    draw = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw <= cumulative:
            return index
    return len(probabilities) - 1


def generate_sequences(model, count, length, seed):
    rng = random.Random(seed)
    sequences = []

    for _ in range(count):
        state = sample_index(model.initial, rng)
        observations = []

        for _ in range(length):
            observation_index = sample_index(model.emission[state], rng)
            observations.append(model.observations[observation_index])
            state = sample_index(model.transition[state], rng)

        sequences.append(tuple(observations))

    return sequences


def permutations(items):
    if len(items) <= 1:
        yield tuple(items)
        return

    for index, item in enumerate(items):
        remaining = items[:index] + items[index + 1:]
        for suffix in permutations(remaining):
            yield (item,) + suffix


def aligned_errors(true_model, learned_model):
    """Return minimum MAE after consistently permuting learned states."""
    true_transition = true_model.transition
    true_emission = true_model.emission
    best = None

    for order in permutations(list(range(len(true_model.hidden_states)))):
        aligned_transition = tuple(
            tuple(learned_model.transition[order[i]][order[j]]
                  for j in range(len(order)))
            for i in range(len(order))
        )
        aligned_emission = tuple(
            learned_model.emission[order[i]]
            for i in range(len(order))
        )

        transition_errors = [
            abs(true_transition[i][j] - aligned_transition[i][j])
            for i in range(len(order))
            for j in range(len(order))
        ]
        emission_errors = [
            abs(true_emission[i][j] - aligned_emission[i][j])
            for i in range(len(order))
            for j in range(len(true_model.observations))
        ]

        transition_mae = sum(transition_errors) / len(transition_errors)
        emission_mae = sum(emission_errors) / len(emission_errors)
        total_mae = (
            sum(transition_errors) + sum(emission_errors)
        ) / (len(transition_errors) + len(emission_errors))

        candidate = (total_mae, transition_mae, emission_mae)
        if best is None or candidate < best:
            best = candidate

    return best


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        sequences = generate_sequences(
            TRUE_MODEL, SEQUENCE_COUNT, SEQUENCE_LENGTH, seed
        )
        result = fit_baum_welch(
            sequences,
            initial_model=HMMModel(),
            max_iterations=500,
            tolerance=1e-6,
        )

        total_mae, transition_mae, emission_mae = aligned_errors(
            TRUE_MODEL, result.model
        )
        final_likelihood = result.log_likelihood_history[-1]

        rows.append({
            "seed": seed,
            "converged": result.converged,
            "iterations": result.iterations,
            "final_log_likelihood": final_likelihood,
            "transition_mae": transition_mae,
            "emission_mae": emission_mae,
            "combined_mae": total_mae,
        })

        print(
            f"Seed {seed:02d}: converged={result.converged}, "
            f"iterations={result.iterations}, "
            f"transition_MAE={transition_mae:.5f}, "
            f"emission_MAE={emission_mae:.5f}, "
            f"combined_MAE={total_mae:.5f}"
        )

    csv_path = OUTPUT_DIR / "robustness_results.csv"
    columns = list(rows[0].keys())

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        import csv
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    converged_count = sum(row["converged"] for row in rows)

    def mean(key):
        return sum(row[key] for row in rows) / len(rows)

    def population_sd(key):
        average = mean(key)
        return (
            sum((row[key] - average) ** 2 for row in rows) / len(rows)
        ) ** 0.5

    report_path = OUTPUT_DIR / "robustness_summary.txt"
    with report_path.open("w", encoding="utf-8") as report:
        report.write("HMM multi-seed parameter-recovery robustness\n")
        report.write(f"Seeds: {list(SEEDS)}\n")
        report.write(f"Sequences per seed: {SEQUENCE_COUNT}\n")
        report.write(f"Length per sequence: {SEQUENCE_LENGTH}\n")
        report.write(f"Observations per seed: {SEQUENCE_COUNT * SEQUENCE_LENGTH}\n")
        report.write(f"Converged runs: {converged_count}/{len(rows)}\n")
        for key in (
            "iterations",
            "final_log_likelihood",
            "transition_mae",
            "emission_mae",
            "combined_mae",
        ):
            report.write(
                f"{key}: mean={mean(key):.6f}, "
                f"population_sd={population_sd(key):.6f}\n"
            )
        report.write(
            "\nAll data are synthetic and generated from the known HMM. "
            "Results do not establish performance on real warehouse data.\n"
        )

    print(f"\nConverged runs: {converged_count}/{len(rows)}")
    print(f"Mean transition MAE: {mean('transition_mae'):.6f}")
    print(f"Mean emission MAE: {mean('emission_mae'):.6f}")
    print(f"Mean combined MAE: {mean('combined_mae'):.6f}")
    print(f"Results CSV: {csv_path}")
    print(f"Summary: {report_path}")


if __name__ == "__main__":
    main()

