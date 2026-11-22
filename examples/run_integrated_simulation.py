"""Run an end-to-end synthetic warehouse congestion simulation."""

import argparse
import csv
from pathlib import Path

from mapf_warehouse.models.warehouse import Warehouse
from mapf_warehouse.simulation.environment import SimulationEnvironment


def run_demo(
    steps: int = 10,
    seed: int = 42,
    missing_probability: float = 0.1,
    output_path: Path = Path("results/integrated_simulation_demo.csv"),
) -> None:
    if steps <= 0:
        raise ValueError("steps must be positive")

    warehouse = Warehouse(
        rows=6,
        cols=8,
        obstacles={(1, 3), (2, 3), (4, 5)},
    )
    environment = SimulationEnvironment(
        warehouse,
        seed=seed,
        missing_probability=missing_probability,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "step",
                "row",
                "col",
                "observation",
                "risk",
                "p_congested",
                "p_blocked",
            ],
        )
        writer.writeheader()

        for _ in range(steps):
            risks = environment.step()

            print(f"\nStep {environment.step_number}")
            print("Cell       Observation   Risk")

            for position in sorted(risks):
                observation = environment.last_observations[position]
                probabilities = environment.risk_map.probabilities_at(position)
                risk = risks[position]

                print(
                    f"{position!s:10} "
                    f"{observation!s:12} "
                    f"{risk:.3f}"
                )

                writer.writerow(
                    {
                        "step": environment.step_number,
                        "row": position[0],
                        "col": position[1],
                        "observation": observation or "MISSING",
                        "risk": f"{risk:.6f}",
                        "p_congested": (
                            f"{probabilities['CONGESTED']:.6f}"
                        ),
                        "p_blocked": f"{probabilities['BLOCKED']:.6f}",
                    }
                )
                rows_written += 1

            average_risk = sum(risks.values()) / len(risks)
            high_risk_cells = sum(value >= 0.5 for value in risks.values())

            print(f"Average cell risk: {average_risk:.3f}")
            print(f"Cells with risk >= 0.5: {high_risk_cells}")

    print("\nSimulation complete.")
    print(f"Steps: {steps}")
    print(f"Traversable cells: {warehouse.rows * warehouse.cols - len(warehouse.obstacles)}")
    print(f"CSV rows written: {rows_written}")
    print(f"Output: {output_path.resolve()}")
    print("Note: observations and HMM parameters are synthetic/illustrative.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the integrated synthetic congestion simulation."
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-probability", type=float, default=0.1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/integrated_simulation_demo.csv"),
    )
    args = parser.parse_args()

    if not 0.0 <= args.missing_probability <= 1.0:
        parser.error("--missing-probability must be between 0 and 1")

    run_demo(
        steps=args.steps,
        seed=args.seed,
        missing_probability=args.missing_probability,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
