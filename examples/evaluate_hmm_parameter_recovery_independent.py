import itertools
import random
from pathlib import Path

from mapf_warehouse.probabilistic import HMMModel, fit_baum_welch

SEED = 42
RESTARTS = 5
SEQUENCE_COUNT = 300
SEQUENCE_LENGTH = 100
MAX_ITERATIONS = 1000
OUTPUT = Path("results/hmm_parameter_recovery_independent_v3")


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
            obs = sample_index(model.emission[state], rng)
            observations.append(model.observations[obs])
            state = sample_index(model.transition[state], rng)

        sequences.append(tuple(observations))

    return sequences


def random_model(seed):
    """Create a reproducible model independent of the true parameters."""
    rng = random.Random(seed)

    def random_row(size):
        values = [rng.uniform(0.1, 1.0) for _ in range(size)]
        total = sum(values)
        return tuple(value / total for value in values)

    n = len(TRUE_MODEL.hidden_states)
    m = len(TRUE_MODEL.observations)

    return HMMModel(
        hidden_states=TRUE_MODEL.hidden_states,
        observations=TRUE_MODEL.observations,
        initial=random_row(n),
        transition=tuple(random_row(n) for _ in range(n)),
        emission=tuple(random_row(m) for _ in range(n)),
    )


def matrix_mae(left, right):
    values = [
        abs(left[i][j] - right[i][j])
        for i in range(len(left))
        for j in range(len(left[i]))
    ]
    return sum(values) / len(values)


def align_states(true_model, learned_model):
    """Find the state permutation minimizing combined A/B/initial error."""
    n = len(true_model.hidden_states)
    best = None

    for permutation in itertools.permutations(range(n)):
        aligned_initial = tuple(
            learned_model.initial[permutation[i]] for i in range(n)
        )
        aligned_transition = tuple(
            tuple(
                learned_model.transition[permutation[i]][permutation[j]]
                for j in range(n)
            )
            for i in range(n)
        )
        aligned_emission = tuple(
            learned_model.emission[permutation[i]] for i in range(n)
        )

        initial_mae = sum(
            abs(true_model.initial[i] - aligned_initial[i])
            for i in range(n)
        ) / n
        transition_mae = matrix_mae(
            true_model.transition, aligned_transition
        )
        emission_mae = matrix_mae(true_model.emission, aligned_emission)

        score = (initial_mae + transition_mae + emission_mae) / 3

        if best is None or score < best[0]:
            best = (
                score,
                initial_mae,
                transition_mae,
                emission_mae,
            )

    return best


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sequences = generate_sequences(
        TRUE_MODEL, SEQUENCE_COUNT, SEQUENCE_LENGTH, SEED
    )

    results = []

    for restart in range(RESTARTS):
        model_seed = SEED + 1000 + restart
        starting_model = random_model(model_seed)

        result = fit_baum_welch(
            sequences,
            initial_model=starting_model,
            max_iterations=MAX_ITERATIONS,
            tolerance=1e-6,
        )

        errors = align_states(TRUE_MODEL, result.model)
        final_likelihood = sum(
            __import__(
                "mapf_warehouse.probabilistic.baum_welch",
                fromlist=["_forward_backward"],
            )._forward_backward(result.model, sequence)[2]
            for sequence in sequences
        )

        row = {
            "restart": restart + 1,
            "seed": model_seed,
            "converged": result.converged,
            "iterations": result.iterations,
            "log_likelihood": final_likelihood,
            "initial_mae": errors[1],
            "transition_mae": errors[2],
            "emission_mae": errors[3],
            "combined_mae": errors[0],
        }
        results.append(row)

        print(
            f"Restart {row['restart']}: "
            f"converged={row['converged']}, "
            f"iterations={row['iterations']}, "
            f"logL={row['log_likelihood']:.3f}, "
            f"initial_MAE={row['initial_mae']:.5f}, "
            f"transition_MAE={row['transition_mae']:.5f}, "
            f"emission_MAE={row['emission_mae']:.5f}, "
            f"combined_MAE={row['combined_mae']:.5f}"
        )

    report = OUTPUT / "independent_recovery.txt"
    with report.open("w", encoding="utf-8") as handle:
        handle.write("Independent HMM parameter recovery\n")
        handle.write(f"Data seed: {SEED}\n")
        handle.write(f"Restarts: {RESTARTS}\n")
        handle.write(f"Sequences: {SEQUENCE_COUNT}\n")
        handle.write(f"Sequence length: {SEQUENCE_LENGTH}\n\n")

        for row in results:
            handle.write(str(row) + "\n")

        best = max(results, key=lambda item: item["log_likelihood"])
        handle.write("\nBest restart by log-likelihood:\n")
        handle.write(str(best) + "\n")

    print(f"\nReport saved to: {report}")


if __name__ == "__main__":
    main()
