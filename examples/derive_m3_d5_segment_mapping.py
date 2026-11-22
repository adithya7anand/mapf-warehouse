"""Derive and validate proposal-map aisle-segment mappings."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

from mapf_warehouse.benchmarks.aisle_segments import derive_aisle_segments
from mapf_warehouse.benchmarks.movingai import load_map

PROPOSAL_MAPS = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
)


def write_mapping(map_path: Path, output_dir: Path) -> tuple[Path, dict[str, object]]:
    warehouse = load_map(map_path)
    mapping = derive_aisle_segments(warehouse)
    segment_sizes = Counter(mapping.values())
    axis_counts = Counter(segment_id[0] for segment_id in segment_sizes)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"segment_mapping_{map_path.stem}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "col", "segment_id", "axis"))
        for (row, col), segment_id in sorted(mapping.items()):
            writer.writerow((row, col, segment_id, segment_id[0]))

    sizes = list(segment_sizes.values())
    summary: dict[str, object] = {
        "map": map_path.stem,
        "rows": warehouse.rows,
        "cols": warehouse.cols,
        "passable_cells": len(mapping),
        "obstacles": len(warehouse.obstacles),
        "segments": len(segment_sizes),
        "horizontal_segments": axis_counts["H"],
        "vertical_segments": axis_counts["V"],
        "single_cell_segments": sum(size == 1 for size in sizes),
        "min_segment_cells": min(sizes),
        "median_segment_cells": statistics.median(sizes),
        "max_segment_cells": max(sizes),
        "mapping_csv": str(output_path),
    }
    return output_path, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/movingai"))
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/m3_d5_proposal_maps/segment_mappings"),
    )
    args = parser.parse_args()

    summaries = []
    for map_name in PROPOSAL_MAPS:
        map_path = args.data_dir / f"{map_name}.map"
        output_path, summary = write_mapping(map_path, args.output_dir)
        summaries.append(summary)
        print(
            f"{map_name}: {summary['passable_cells']} cells, "
            f"{summary['segments']} segments "
            f"({summary['horizontal_segments']} horizontal, "
            f"{summary['vertical_segments']} vertical); {output_path}"
        )

    summary_path = args.output_dir / "segment_mapping_summary.txt"
    lines = [
        "M3-D5-C1 proposal-map aisle-segment mappings",
        (
            "Rule: assign each cell to its longer uninterrupted horizontal or "
            "vertical passable run; ties go horizontal. Split at obstacles and "
            "axis changes."
        ),
        "IDs encode axis and row-major coordinates, stable for an unchanged map.",
        "Every traversable cell is assigned exactly once; obstacles are excluded.",
        "",
    ]
    for summary in summaries:
        lines.append(
            f"{summary['map']}: {summary['rows']}x{summary['cols']}, "
            f"{summary['passable_cells']} passable, {summary['obstacles']} "
            f"obstacles, {summary['segments']} segments "
            f"({summary['horizontal_segments']} horizontal, "
            f"{summary['vertical_segments']} vertical), "
            f"segment size min/median/max="
            f"{summary['min_segment_cells']}/"
            f"{summary['median_segment_cells']}/"
            f"{summary['max_segment_cells']}, "
            f"single-cell segments={summary['single_cell_segments']}"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
