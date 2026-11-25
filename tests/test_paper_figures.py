"""Paper figures are redrawn only from committed report CSVs."""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("paper_figures", ROOT / "paper" / "figures.py")
figures = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(figures)


def test_module_figures_render_from_committed_reports(tmp_path):
    outputs = [
        figures.e1_accuracy(ROOT / "results/paper/m1/drop04-heldout", tmp_path),
        figures.e4_learning(ROOT / "results/paper/m2/train-v1", tmp_path),
        figures.e7_static(ROOT / "results/paper/m3/heldout-v1/report", tmp_path),
    ]
    for pdf in outputs:
        assert pdf.stat().st_size > 1000
        assert pdf.with_suffix(".png").stat().st_size > 1000
        # No creation timestamp, so a rebuild from the same CSVs is byte-stable.
        assert b"/CreationDate" not in pdf.read_bytes()


def _paired_csv(directory: Path, *, drop: tuple[str, str, str] | None = None) -> Path:
    report = directory / "report"
    report.mkdir()
    fields = ["group", "reference", "treatment", "metric", "expected_pairs", "n_pairs",
              "mean_difference", "bootstrap_interval"]
    with (report / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in ("warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2"):
            for rate in (0.005, 0.05):
                for reference, treatment, *_ in figures.CONTRASTS:
                    for metric, *_ in figures.METRICS:
                        if drop == (reference, treatment, metric):
                            continue
                        # One undefined service-time pair keeps its reduced count visible.
                        short = metric == "mean_service_time_completed" and rate == 0.005
                        writer.writerow({
                            "group": json.dumps({"map_name": name, "arrival_rate": rate}),
                            "reference": reference, "treatment": treatment, "metric": metric,
                            "expected_pairs": 10, "n_pairs": 9 if short else 10,
                            "mean_difference": 0.5, "bootstrap_interval": "[0.1, 0.9]"})
    return report


def test_e9_figure_uses_every_primary_contrast(tmp_path):
    pdf = figures.e9_primary(_paired_csv(tmp_path), tmp_path / "out")
    assert pdf.name == "fig_e9_primary_paper.pdf" and pdf.stat().st_size > 1000


def test_e9_figure_refuses_a_missing_contrast(tmp_path):
    report = _paired_csv(tmp_path, drop=("hmm_risk", "oracle_system", "throughput_per_tick"))
    with pytest.raises(ValueError, match="expected one"):
        figures.e9_primary(report, tmp_path / "out")
