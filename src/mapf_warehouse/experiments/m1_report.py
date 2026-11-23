"""Seed-level comparisons and publication exports for E1–E3."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mapf_warehouse.experiments.m1_metrics import ESTIMATORS
from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import atomic_json, write_csv

METRICS = ("accuracy", "log_loss", "brier", "ece")


def summarize_m1(output: Path, *, plots: bool = False):
    manifest = json.loads((output / "manifest.json").read_text())
    groups, results, fits = defaultdict(dict), [], []
    for case in manifest["jobs"]:
        parameters = case["parameters"]
        path = output / case["attempts"][-1]["result"] if case["attempts"] else None
        result = json.loads(path.read_text()) if path and path.exists() else {"status": case["status"]}
        if parameters["kind"] == "fit":
            fits.append({"case_id": case["id"], **parameters, **result})
            continue
        params = {key: value for key, value in parameters.items() if key != "seed"}
        key = json.dumps(params, sort_keys=True)
        groups[key][parameters["seed"]] = result
        if result["status"] == "complete":
            results.append(result)
    comparisons, means = [], []
    for group, samples in groups.items():
        params = json.loads(group)
        for estimator in ESTIMATORS:
            valid = {seed: next((r for r in result.get("estimators", [])
                                 if r["estimator"] == estimator and r["status"] == "complete"), None)
                     for seed, result in samples.items()}
            usable = {seed: row for seed, row in valid.items() if row is not None}
            means.append({**params, "estimator": estimator, "planned_seeds": len(samples),
                          "usable_seeds": len(usable),
                          **{m: float(np.mean([r[m] for r in usable.values()])) if usable else None
                             for m in METRICS}})
            if estimator == "stationary":
                continue
            for metric in METRICS:
                reference = {seed: next((r[metric] for r in result.get("estimators", [])
                                         if r["estimator"] == "stationary" and r["status"] == "complete"), None)
                             for seed, result in samples.items()}
                missing = [seed for seed in samples if seed not in usable or reference[seed] is None]
                row = {**params, "estimator": estimator, "reference": "stationary", "metric": metric,
                       "missing_seeds": missing, "status": "incomplete_pairs" if missing else "complete"}
                if not missing:
                    row.update(paired_summary(reference, {seed: r[metric] for seed, r in usable.items()}))
                comparisons.append(row)
    summary = {
        "purpose": manifest["purpose"], "runner_seconds": manifest["runner_seconds"],
        "planned_jobs": len(manifest["jobs"]),
        "status_counts": {status: sum(c["status"] == status for c in manifest["jobs"])
                          for status in sorted({c["status"] for c in manifest["jobs"]})},
        "fitting": {"planned": len(fits), "returned": sum(f.get("status") == "complete" for f in fits),
                    "converged": sum(f.get("converged", False) for f in fits),
                    "emission_order_valid": sum(f.get("emission_order_valid", False) for f in fits)},
        "held_out_evaluation": manifest["purpose"] == "final",
        "selection_rule": "Maximum observation-only validation likelihood among finite emission-order-valid fits; convergence is reported, not required. No truth labels or test scores used.",
        "means": means, "paired_vs_stationary": comparisons,
        "inference_note": "Independent seed units; percentile bootstrap and unadjusted exploratory sign tests. Pilot results are validation diagnostics, not held-out claims.",
    }
    fit_groups = defaultdict(list)
    for fit in fits:
        fit_groups[(fit["study"], fit["noise"], fit["length"], fit["segments"])].append(fit)
    summary["learning_groups"] = [
        {"study": key[0], "noise": key[1], "length": key[2], "segments": key[3],
         "planned_restarts": len(group), "returned": sum(f.get("status") == "complete" for f in group),
         "converged": sum(f.get("converged", False) for f in group),
         "emission_order_valid": sum(f.get("emission_order_valid", False) for f in group)}
        for key, group in sorted(fit_groups.items())
    ]
    atomic_json(output / "summary.json", summary)
    write_csv(output / "means.csv", means)
    write_csv(output / "paired_comparisons.csv", comparisons)
    write_csv(output / "learning_groups.csv", summary["learning_groups"])
    if plots:
        plot_results(output, manifest, results, fits, means)
    return summary


def plot_results(output, manifest, results, fits, means):
    from mapf_warehouse.experiments.plotting import STYLE, plt
    colors = dict(zip(ESTIMATORS, ("#2364aa", "#d56a28", "#29865a", "#6b5b95"), strict=True))
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    label = "Validation pilot" if manifest["purpose"] != "final" else "Held-out evaluation"

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(STYLE):
        noises = manifest["config"]["noise_levels"]
        for metric in METRICS:
            row_count = (len(noises) + 3) // 3
            fig, axes = plt.subplots(row_count, 3, figsize=(10, 2.7 * row_count), squeeze=False)
            for noise, axis in zip(noises, axes.flat, strict=False):
                for estimator in ESTIMATORS:
                    rows = sorted((r for r in means if r["study"] == "E1" and r["noise"] == noise
                                   and r["estimator"] == estimator and r[metric] is not None),
                                  key=lambda r: r["missing"])
                    axis.plot([r["missing"] for r in rows], [r[metric] for r in rows],
                              marker="o", markersize=3, label=estimator, color=colors[estimator])
                axis.set(title=f"Emission noise = {noise:g}", xlabel="Missing report probability", ylabel=metric)
            for axis in list(axes.flat)[len(noises):]:
                axis.axis("off")
            handles, labels = axes.flat[0].get_legend_handles_labels()
            axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
            fig.suptitle(f"{label}: E1 {metric} (mean across seeds)", fontsize=11)
            save(fig, f"e1_{metric}")

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for axis, kind in zip(axes, ("top_label", "nonfree_risk"), strict=True):
            for estimator in ESTIMATORS:
                bins = defaultdict(lambda: np.zeros(3))
                # Predeclared reference cell: zero added noise, largest dropout.
                for result in results:
                    job = result["parameters"]
                    if job["study"] != "E1" or job["noise"] != 0 or job["missing"] != max(manifest["config"]["missing_probabilities"]):
                        continue
                    for row in result["estimators"]:
                        if row["estimator"] == estimator:
                            for b in row.get("calibration", []):
                                if b["kind"] == kind:
                                    bins[b["bin"]] += (b["count"], b["predicted_sum"], b["actual_sum"])
                occupied = [bins[k] for k in sorted(bins) if bins[k][0] > 0]
                axis.plot([b[1] / b[0] for b in occupied], [b[2] / b[0] for b in occupied],
                          "o-", markersize=3, label=estimator, color=colors[estimator])
            axis.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1)
            axis.set(title=kind, xlabel="Mean predicted probability", ylabel="Observed frequency",
                     xlim=(0, 1), ylim=(0, 1))
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{label}: reliability, noise=0, highest dropout")
        save(fig, "e1_reliability")

        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
        for axis, parameter in zip(axes, ("transition", "emission", "initial"), strict=True):
            for group_index, segments in enumerate(manifest["config"]["learning_segments"]):
                color = f"C{group_index % 10}"
                x, y = [], []
                for length in manifest["config"]["learning_lengths"]:
                    group = [f for f in fits if f.get("study") == "E2" and f.get("parameter_errors")
                             and f["length"] == length and f["segments"] == segments]
                    values = [f["parameter_errors"][parameter + "_rmse"] for f in group]
                    if values:
                        x.append(length)
                        y.append(float(np.mean(values)))
                        axis.scatter([length] * len(values), values, s=10, alpha=0.35, color=color)
                axis.plot(x, y, "o-", label=f"{segments} segments/seed", color=color)
            axis.set(title=parameter, xlabel="Log length", ylabel="RMSE (all ordered fits)")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{label}: E2 parameter recovery; dots are restarts")
        save(fig, "e2_parameter_recovery")

        fig, axis = plt.subplots(figsize=(6.5, 3.4))
        for fit in fits:
            if fit.get("study") == "E1" and fit.get("noise") == 0 and fit.get("curve"):
                axis.plot(np.arange(len(fit["curve"])), np.asarray(fit["curve"]) / fit["training_ticks"],
                          label=f"{fit['restart_seed']} ({'converged' if fit['converged'] else 'capped'})")
        axis.set(xlabel="Likelihood evaluation index (initial model = 0)",
                 ylabel="Training log likelihood / tick", title=f"{label}: baseline-noise EM restarts")
        axis.legend(fontsize=7)
        save(fig, "e2_likelihood_curves")

        fig, axes = plt.subplots(1, len(manifest["config"]["maps"]), figsize=(9, 3.5), squeeze=False)
        for name, axis in zip(manifest["config"]["maps"], axes.flat, strict=True):
            for radius in manifest["config"]["report_radii"]:
                counts, coverage = [], []
                for fleet in manifest["config"]["fleets"]:
                    values = [r["eligibility_rate"] for r in results
                              if r["parameters"].get("map_name") == name
                              and r["parameters"]["fleet"] == fleet and r["parameters"]["radius"] == radius]
                    if values:
                        counts.append(fleet)
                        coverage.append(float(np.mean(values)))
                axis.plot(counts, coverage, "o-", label=f"radius {radius}")
            axis.set(title=f"Warehouse {name[-1]}", xlabel="Patrol robots", ylabel="Eligible segment-tick fraction")
            axis.legend(fontsize=7)
        fig.suptitle(f"{label}: E3 coverage by fleet and radius")
        save(fig, "e3_coverage")

        fig, axes = plt.subplots(1, len(manifest["config"]["maps"]), figsize=(9, 3.5), squeeze=False)
        for name, axis in zip(manifest["config"]["maps"], axes.flat, strict=True):
            for estimator in ESTIMATORS:
                for fleet in manifest["config"]["fleets"]:
                    for radius in manifest["config"]["report_radii"]:
                        group = [r for r in results if r["parameters"].get("map_name") == name
                                 and r["parameters"]["fleet"] == fleet and r["parameters"]["radius"] == radius]
                        values = [row["accuracy"] for r in group for row in r["estimators"]
                                  if row["estimator"] == estimator and row["status"] == "complete"]
                        if values:
                            axis.scatter(np.mean([r["eligibility_rate"] for r in group]), np.mean(values),
                                         color=colors[estimator], s=20, label=estimator,
                                         marker=("o", "s", "^")[radius % 3])
            axis.set(title=f"Warehouse {name[-1]}", xlabel="Eligible segment-tick fraction", ylabel="Accuracy")
        from matplotlib.lines import Line2D
        method_handles = [Line2D([], [], color=colors[name], marker="o", linestyle="", label=name)
                          for name in ESTIMATORS]
        axes.flat[0].legend(handles=method_handles, fontsize=7)
        radius_handles = [Line2D([], [], color="#555555", marker=("o", "s", "^")[radius % 3],
                                 linestyle="", label=f"radius {radius}")
                          for radius in manifest["config"]["report_radii"]]
        axes.flat[-1].add_artist(axes.flat[-1].legend(handles=radius_handles, fontsize=7, loc="lower right"))
        fig.suptitle(f"{label}: E3 patrol coverage; markers distinguish radii")
        save(fig, "e3_coverage_accuracy")
