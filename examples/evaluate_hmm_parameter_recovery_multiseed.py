import itertools
import json
import random
from pathlib import Path

from mapf_warehouse.probabilistic import HMMModel, fit_baum_welch
from mapf_warehouse.probabilistic.hmm import canonicalize_states

DATA_SEEDS = (7, 21, 99)
RESTARTS = 5
SEQUENCE_COUNT = 300
SEQUENCE_LENGTH = 100
MAX_ITERATIONS = 1000
OUTPUT_ROOT = Path("results/hmm_parameter_recovery_multiseed")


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



def generate_sequences(model, count, length, seed, return_states=False):
    rng = random.Random(seed)
    sequences = []
    state_sequences = []

    for _ in range(count):
        state = sample_index(model.initial, rng)
        observations = []
        hidden_states = []

        for _ in range(length):
            hidden_states.append(model.hidden_states[state])

            obs = sample_index(model.emission[state], rng)
            observations.append(model.observations[obs])

            state = sample_index(model.transition[state], rng)

        sequences.append(tuple(observations))
        state_sequences.append(tuple(hidden_states))

    if return_states:
        return sequences, state_sequences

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

        emission_mae = matrix_mae(
            true_model.emission, aligned_emission
        )

        score = (initial_mae + transition_mae + emission_mae) / 3

        if best is None or score < best[0]:
            best = (
                score,
                initial_mae,
                transition_mae,
                emission_mae,
                permutation,
                aligned_initial,
                aligned_transition,
                aligned_emission,
            )

    return best




def main():
    for data_seed in DATA_SEEDS:
        output = OUTPUT_ROOT / f"seed_{data_seed}"
        output.mkdir(parents=True, exist_ok=True)

        sequences, state_sequences = generate_sequences(
            TRUE_MODEL,
            SEQUENCE_COUNT,
            SEQUENCE_LENGTH,
            data_seed,
            return_states=True,
        )
        state_counts = {
            state: sum(
                sequence.count(state)
                for sequence in state_sequences
            )
            for state in TRUE_MODEL.hidden_states
        }

        observation_counts = {
            observation: sum(
                sequence.count(observation)
                for sequence in sequences
            )
            for observation in TRUE_MODEL.observations
        }

        total_states = sum(state_counts.values())
        total_observations = sum(observation_counts.values())

        print("\nHidden state vs observation counts:")

        for state in TRUE_MODEL.hidden_states:
            row_counts = {
                observation: 0
                for observation in TRUE_MODEL.observations
            }

            for hidden_sequence, observation_sequence in zip(
                state_sequences, sequences
            ):
                for hidden_state, observation in zip(
                    hidden_sequence, observation_sequence
                ):
                    if hidden_state == state:
                        row_counts[observation] += 1

            print(f"  {state}: {row_counts}")

        print("\nHidden-state transition counts:")

        transition_counts = {
            source: {
                target: 0
                for target in TRUE_MODEL.hidden_states
            }
            for source in TRUE_MODEL.hidden_states
        }

        for hidden_sequence in state_sequences:
            for source, target in zip(
                hidden_sequence[:-1],
                hidden_sequence[1:]
            ):
                transition_counts[source][target] += 1

        for source, targets in transition_counts.items():
            print(f"  {source}: {targets}")

        print(f"\nDataset diagnostics — seed {data_seed}")
        print("Hidden-state occupancy:")
        for state, count in state_counts.items():
            print(
                f"  {state}: {count} "
                f"({count / total_states:.2%})"
            )

        print("Observation frequencies:")
        for observation, count in observation_counts.items():
            print(
                f"  {observation}: {count} "
                f"({count / total_observations:.2%})"
            )

        results = []
        best_result = None
        best_row = None

        for restart in range(RESTARTS):
            model_seed = data_seed + 1000 + restart
            starting_model = random_model(model_seed)

            result = fit_baum_welch(
                sequences,
                initial_model=starting_model,
                max_iterations=MAX_ITERATIONS,
                tolerance=1e-6,
            )

            errors = align_states(TRUE_MODEL, result.model)

            if restart == 0:
                print("\nParameter comparison for data seed", data_seed)
                print("State alignment:", errors[4])

                print("\nTrue initial distribution:")
                print(TRUE_MODEL.initial)

                print("Learned initial distribution:")
                print(errors[5])

                print("\nTrue transition matrix:")
                for row in TRUE_MODEL.transition:
                    print(row)

                print("Learned transition matrix:")
                for row in errors[6]:
                    print(row)

                print("\nTrue emission matrix:")
                for row in TRUE_MODEL.emission:
                    print(row)

                print("Learned emission matrix:")
                for row in errors[7]:
                    print(row)

            forward_backward = __import__(
                "mapf_warehouse.probabilistic.baum_welch",
                fromlist=["_forward_backward"],
            )._forward_backward

            final_likelihood = sum(
                forward_backward(result.model, sequence)[2]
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

            if result.converged and (
                best_row is None
                or final_likelihood > best_row["log_likelihood"]
            ):
                best_result = result
                best_row = row.copy()

            print(
                f"Data seed {data_seed} | Restart {row['restart']}: "
                f"converged={row['converged']}, "
                f"iterations={row['iterations']}, "
                f"logL={row['log_likelihood']:.3f}, "
                f"initial_MAE={row['initial_mae']:.5f}, "
                f"transition_MAE={row['transition_mae']:.5f}, "
                f"emission_MAE={row['emission_mae']:.5f}, "
                f"combined_MAE={row['combined_mae']:.5f}"
            )

        if best_result is None:
            raise RuntimeError(
                f"No converged HMM model found for data seed {data_seed}"
            )

        best_model = canonicalize_states(best_result.model)

        model_data = {
            "hidden_states": list(best_model.hidden_states),
            "observations": list(best_model.observations),
            "initial": list(best_model.initial),
            "transition": [list(row) for row in best_model.transition],
            "emission": [list(row) for row in best_model.emission],
            "training": {
                "data_seed": data_seed,
                "restart": best_row["restart"],
                "model_seed": best_row["seed"],
                "iterations": best_row["iterations"],
                "log_likelihood": best_row["log_likelihood"],
                "converged": best_row["converged"],
            },
        }

        model_file = output / "best_model.json"
        model_file.write_text(
            json.dumps(model_data, indent=2),
            encoding="utf-8",
        )

        report = output / "independent_recovery.txt"
        with report.open("w", encoding="utf-8") as handle:
            handle.write("Independent HMM parameter recovery\n")
            handle.write(f"Data seed: {data_seed}\n")
            handle.write(f"Restarts: {RESTARTS}\n")
            handle.write(f"Sequences: {SEQUENCE_COUNT}\n")
            handle.write(f"Sequence length: {SEQUENCE_LENGTH}\n\n")

            for row in results:
                handle.write(str(row) + "\n")

            handle.write("\nBest converged restart by log-likelihood:\n")
            handle.write(str(best_row) + "\n")
            handle.write("\nCanonical hidden-state order:\n")
            handle.write(str(best_model.hidden_states) + "\n")
            handle.write(f"\nSaved model: {model_file}\n")

        print(f"Report saved to: {report}")
        print(f"Best model saved to: {model_file}\n")


if __name__ == "__main__":
    main()
