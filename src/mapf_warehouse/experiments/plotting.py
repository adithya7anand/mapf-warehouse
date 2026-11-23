"""One export style for seed-level paper figures; no implicit aggregation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "savefig.dpi": 200,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def plot_paired_differences(summaries: dict[str, dict], output: Path, *, metric: str) -> None:
    """Export PNG/PDF from paired_summary outputs; missing CIs stay explicit."""
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(6.4, max(2.5, 0.45 * len(summaries))))
        for index, (label, summary) in enumerate(summaries.items()):
            center = summary["mean_difference"]
            bounds = summary["bootstrap_interval"]
            axis.scatter([center], [index], color="#2364aa", zorder=3)
            if bounds is not None:
                axis.hlines(index, *bounds, color="#2364aa", linewidth=2)
            axis.annotate(f"n={summary['n_pairs']}" + ("; CI unavailable" if bounds is None else ""),
                          (center, index), xytext=(5, 5), textcoords="offset points", fontsize=7)
        axis.set_yticks(np.arange(len(summaries)), list(summaries))
        axis.axvline(0, color="#555555", linewidth=0.8)
        axis.set_xlabel(f"{metric}: treatment − reference")
        fig.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            fig.savefig(output.with_suffix(suffix), bbox_inches="tight")
        plt.close(fig)
