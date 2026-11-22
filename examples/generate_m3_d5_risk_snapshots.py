"""Generate deterministic one-step HMM risk snapshots for proposal maps."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from mapf_warehouse.benchmarks.movingai import load_map
from mapf_warehouse.simulation import SimulationEnvironment

PROPOSAL_MAPS = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
)


def generate_snapshot(map_path: Path, output_path: Path, seed: int) -> int:
    """Run one seeded observation step and save posterior risk per cell."""
    warehouse = load_map(map_path)
    environment = SimulationEnvironment(warehouse, seed=seed)
    risk_snapshot = environment.step()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "col", "timestep", "risk"))
        for (row, col), risk in sorted(risk_snapshot.items()):
            writer.writerow((row, col, 1, f"{risk:.8f}"))
    return len(risk_snapshot)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/movingai")
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/m3_d5_proposal_maps"),
    )
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()

    for index, name in enumerate(PROPOSAL_MAPS):
        map_path = args.data_dir / f"{name}.map"
        output_path = args.output_dir / f"risk_snapshot_{name}.csv"
        count = generate_snapshot(map_path, output_path, args.seed + index)
        print(f"{output_path}: {count} passable cells; seed={args.seed + index}")


if __name__ == "__main__":
    main()
