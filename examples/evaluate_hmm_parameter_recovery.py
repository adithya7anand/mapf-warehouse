import random
from pathlib import Path

from mapf_warehouse.probabilistic.baum_welch import fit_baum_welch
from mapf_warehouse.probabilistic.hmm import HMMModel

SEED = 42
SEQUENCE_COUNT = 300
SEQUENCE_LENGTH = 100
OUTPUT_DIR = Path("results/hmm_parameter_recovery")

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
            observation_index = sample_index(
                model.emission[state], rng
            )
            observations.append(model.observations[observation_index])
            state = sample_index(model.transition[state], rng)

        sequences.append(tuple(observations))

    return sequences


def print_matrix(title, labels, rows):
    print(f"\n{title}")
    print("Rows:", ", ".join(labels))
    for label, row in zip(labels, rows):
        print(f"  {label}: " + ", ".join(f"{value:.4f}" for value in row))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequences = generate_sequences(
        TRUE_MODEL, SEQUENCE_COUNT, SEQUENCE_LENGTH, SEED
    )

    result = fit_baum_welch(
        sequences,
        initial_model=HMMModel(),
        max_iterations=200,
        tolerance=1e-6,
    )

    learned = result.model

    print("HMM PARAMETER RECOVERY EXPERIMENT")
    print(f"Seed: {SEED}")
    print(f"Sequences: {SEQUENCE_COUNT}")
    print(f"Observations per sequence: {SEQUENCE_LENGTH}")
    print(f"Total observations: {SEQUENCE_COUNT * SEQUENCE_LENGTH}")
    print(f"Iterations: {result.iterations}")
    print(f"Converged: {result.converged}")
    print(f"Final log-likelihood: {result.log_likelihood_history[-1]:.6f}")

    print_matrix(
        "TRUE TRANSITION MATRIX",
        TRUE_MODEL.hidden_states,
        TRUE_MODEL.transition,
    )
    print_matrix(
        "LEARNED TRANSITION MATRIX",
        learned.hidden_states,
        learned.transition,
    )
    print_matrix(
        "TRUE EMISSION MATRIX",
        TRUE_MODEL.hidden_states,
        TRUE_MODEL.emission,
    )
    print_matrix(
        "LEARNED EMISSION MATRIX",
        learned.hidden_states,
        learned.emission,
    )

    report_path = OUTPUT_DIR / "parameter_recovery.txt"
    with report_path.open("w", encoding="utf-8") as report:
        report.write("HMM parameter recovery experiment\n")
        report.write(f"Seed: {SEED}\n")
        report.write(f"Sequences: {SEQUENCE_COUNT}\n")
        report.write(f"Sequence length: {SEQUENCE_LENGTH}\n")
        report.write(f"Iterations: {result.iterations}\n")
        report.write(f"Converged: {result.converged}\n")
        report.write(
            f"Final log-likelihood: "
            f"{result.log_likelihood_history[-1]:.12f}\n\n"
        )
        report.write(f"True transition matrix:\n{TRUE_MODEL.transition}\n\n")
        report.write(f"Learned transition matrix:\n{learned.transition}\n\n")
        report.write(f"True emission matrix:\n{TRUE_MODEL.emission}\n\n")
        report.write(f"Learned emission matrix:\n{learned.emission}\n")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
