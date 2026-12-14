"""Redraw the E9 paper figure as SVG so panel 11 of the printed poster stays sharp.

This reuses ``paper/figures.py`` unchanged: the same frozen report CSVs and the
same plotting code. Only the file format changes, from PDF/PNG to vector SVG.
Nothing is simulated and no number changes.

Run from the repository root:

    .venv/bin/python poster/print/make_figures.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper"))

import figures  # paper/figures.py, found through the sys.path entry above

OUTPUT = HERE / "figures"


def _save_svg(fig, destination: Path, name: str) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    target = (destination / name).with_suffix(".svg")
    # A fixed hash salt and no date keep a rebuild from the same CSVs byte-stable.
    figures.plt.rcParams["svg.hashsalt"] = "mapf-warehouse-poster"
    fig.savefig(target, bbox_inches="tight", metadata={"Date": None})
    figures.plt.close(fig)
    return target


def main() -> None:
    figures._save = _save_svg
    drawn = [figures.e9_primary(ROOT / "results/paper/e9/primary-v1/report", OUTPUT)]
    for path in drawn:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
