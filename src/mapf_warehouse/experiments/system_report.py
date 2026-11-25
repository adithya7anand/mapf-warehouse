"""Archive-safe E9 tables, paired seed inference and exogenous-stream audit."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import atomic_json, write_csv

# These columns describe the treatment. Every other configuration value must match.
TREATMENT_FIELDS = {"condition", "planner", "policy", "policy_checkpoint", "policy_hidden_size"}
PRIMARY_PAIRS = (("no_risk", "hmm_risk"), ("no_risk", "oracle_system"),
                 ("hmm_risk", "oracle_system"))


def variant(config: dict, kind: str) -> str:
    if kind == "primary":
        if config["planner"] != "whca_star" or config["policy"] != "risk_aware":
            raise ValueError("primary E9 fixes WHCA* and risk-aware greedy")
        if config["condition"] not in {"no_risk", "hmm_risk", "oracle_system"}:
            raise ValueError("unexpected primary condition")
        return config["condition"]
    changed = [config["condition"] != "hmm_risk", config["planner"] != "whca_star",
               config["policy"] != "risk_aware"]
    if sum(changed) > 1:
        raise ValueError("secondary E9 varies one factor at a time")
    if changed[0]:
        return config["condition"]
    if changed[1]:
        return config["planner"]
    if changed[2]:
        return config["policy"]
    return "hmm_risk"


def read_records(output: Path) -> tuple[dict, list[dict]]:
    """Read only the manifest and aggregate CSV; per-case logs are unnecessary."""
    manifest = json.loads((output / "manifest.json").read_text())
    with (output / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate aggregate case")
    indexed = {r["case_id"]: r for r in rows}
    if indexed.keys() != {c["id"] for c in manifest["cases"]}:
        raise ValueError("aggregate cases differ from planned manifest")
    records = []
    for case in manifest["cases"]:
        row = indexed[case["id"]]
        if row["status"] != case["status"]:
            raise ValueError("aggregate status differs from manifest")
        metrics = {}
        for key, value in row.items():
            if key in case["config"] or key == "case_id":
                continue
            if value in ("True", "False"):
                metrics[key] = value == "True"
            elif value == "":
                metrics[key] = None
            else:
                try:
                    metrics[key] = float(value)
                except ValueError:
                    metrics[key] = value
        records.append({"config": case["config"], "metrics": metrics, "case_id": case["id"]})
    return manifest, records


def analyze(records: list[dict], kind: str) -> dict:
    if kind not in ("primary", "secondary"):
        raise ValueError("unknown E9 report kind")
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in records:
        config = row["config"]
        group = {k: v for k, v in config.items() if k not in TREATMENT_FIELDS | {"seed"}}
        key = json.dumps(group, sort_keys=True)
        groups[key][variant(config, kind)][config["seed"]].append(row)
    summaries, comparisons, audits = [], [], []
    metrics = sorted({k for row in records for k, v in row["metrics"].items()
                      if isinstance(v, (float, int)) and not isinstance(v, bool)}
                     | {"mean_service_time_completed", "p95_service_time_completed",
                        "cohort_completion_fraction", "throughput_per_tick"})
    for group_key, variants in groups.items():
        group = json.loads(group_key)
        for seed in sorted({s for samples in variants.values() for s in samples}):
            rows = [r for samples in variants.values() for r in samples.get(seed, [])]
            full = [r for r in rows if r["metrics"].get("measurement_complete")]
            keys = ("arrival_trace_sha256", "hidden_trace_sha256")
            verified = all(all(r["metrics"].get(k) for r in full)
                           and len({r["metrics"][k] for r in full}) == 1 for k in keys)
            # A partial third case must not hide a mismatch between full cases.
            mismatch = bool(full) and not verified
            audits.append({"group": group, "seed": seed, "planned_cases": len(rows),
                           "full_cases": len(full), "status": "mismatch" if mismatch
                           else "ok" if len(full) == len(rows) else "incomplete"})
        values = {}
        for name, samples in variants.items():
            expected_repeats = 3 if name == "dqn" else 1
            all_rows = [r for rows in samples.values() for r in rows]
            # A repeated checkpoint is not an independent training replicate.
            for rows in samples.values():
                ids = [r["config"].get("policy_checkpoint") for r in rows]
                if len(ids) != len(set(ids)) or len(rows) > expected_repeats:
                    raise ValueError("duplicate seed/checkpoint in E9 comparison")
            for metric in metrics:
                by_seed = {}
                for seed, rows in samples.items():
                    numbers = [r["metrics"].get(metric) for r in rows]
                    if (len(rows) == expected_repeats
                            and all(r["metrics"].get("measurement_complete") for r in rows)
                            and all(isinstance(n, (int, float)) and np.isfinite(n) for n in numbers)):
                        by_seed[seed] = float(np.mean(numbers))
                values[name, metric] = by_seed
                summaries.append({"group": group, "variant": name, "metric": metric,
                                  "planned_seeds": len(samples), "usable_seeds": len(by_seed),
                                  "missing_seeds": sorted(set(samples) - by_seed.keys()),
                                  "mean": float(np.mean(list(by_seed.values()))) if by_seed else None,
                                  "statuses": dict(Counter(r["metrics"].get("status") for r in all_rows))})
        pairs = (PRIMARY_PAIRS if kind == "primary" else
                 [("hmm_risk", name) for name in variants if name != "hmm_risk"])
        for reference, treatment in pairs:
            expected = set(variants.get(reference, {})) | set(variants.get(treatment, {}))
            for metric in metrics:
                a, b = values.get((reference, metric), {}), values.get((treatment, metric), {})
                available = a.keys() & b.keys()
                missing = sorted(expected - available)
                row = {"group": group, "reference": reference, "treatment": treatment,
                       "metric": metric, "expected_pairs": len(expected), "unusable_seeds": missing,
                       "status": "complete_pairs" if available and not missing else "incomplete_pairs"}
                # Preserve conditional completed-service summaries while explicitly
                # disclosing missing/undefined pairs. Never replace them with zero.
                if available:
                    row.update(paired_summary({s: a[s] for s in available}, {s: b[s] for s in available}))
                    row["reference_mean"] = float(np.mean([a[s] for s in available]))
                    row["treatment_mean"] = float(np.mean([b[s] for s in available]))
                comparisons.append(row)
    return {"summary": summaries, "paired": comparisons, "matching": audits}


def summarize_system(output: Path, *, kind: str = "primary", plots: bool = True) -> Path:
    manifest, records = read_records(output)
    report = analyze(records, kind)
    destination = output / "report"
    destination.mkdir(exist_ok=True)
    for key, rows in report.items():
        write_csv(destination / f"{key}.csv", rows)
    metadata = {"purpose": manifest["purpose"], "kind": kind,
                "source_commit": manifest["provenance"]["git_commit"],
                "planned_cases": len(records), "statuses": dict(Counter(
                    r["metrics"]["status"] for r in records)),
                "runner_seconds": manifest["runner_seconds"],
                "matching_statuses": dict(Counter(r["status"] for r in report["matching"])),
                "inference": "95% paired percentile bootstrap, task/congestion seeds; DQN training "
                "seeds averaged within task seed. Incomplete pairs explicitly listed; available-pair "
                "intervals are conditional. Sign tests exploratory and unadjusted.",
                "censoring": "Fixed measurement horizon; service times include only completed tasks. "
                "horizon_reached is expected censoring, not a runner failure. Oracle is current-state "
                "information, not an optimal scheduler or upper bound."}
    atomic_json(destination / "summary.json", metadata)
    if plots:
        plot_system(report, destination, metadata)
    if metadata["matching_statuses"].get("mismatch"):
        raise ValueError("E9 exogenous trajectories do not match; inspect matching.csv")
    return destination


def plot_system(report: dict, destination: Path, metadata: dict) -> None:
    from mapf_warehouse.experiments.plotting import STYLE, plt

    metrics = (("throughput_per_tick", "Throughput (tasks / tick)"),
               ("measurement_backlog_growth_per_tick", "Backlog growth (tasks / tick)"),
               ("mean_service_time_completed", "Service time (completed tasks; ticks)"),
               ("measurement_stalled_robot_count", "Stalled robot-ticks"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for axis, (metric, title) in zip(axes.flat, metrics, strict=True):
            rows = [r for r in report["paired"] if r["metric"] == metric]
            labels = []
            for index, row in enumerate(rows):
                group = row["group"]
                labels.append(f"M{group['map_name'][-1]} λ={group['arrival_rate']:g}: "
                              f"{row['treatment']} − {row['reference']}")
                if "mean_difference" not in row:
                    axis.text(0, index, "unavailable", fontsize=7)
                    continue
                center = row["mean_difference"]
                axis.scatter(center, index, s=18, color="#2364aa")
                if row["bootstrap_interval"] is not None:
                    axis.hlines(index, *row["bootstrap_interval"], color="#2364aa", linewidth=1.5)
                axis.annotate(f" n={row['n_pairs']}" + ("*" if row["unusable_seeds"] else ""),
                              (center, index), fontsize=6, xytext=(3, 3), textcoords="offset points")
            axis.set_yticks(range(len(labels)), labels, fontsize=6)
            axis.axvline(0, color="#888888", linewidth=0.7)
            axis.set_title(title)
            axis.set_xlabel("Paired difference; 95% seed bootstrap CI")
        fig.suptitle(f"E9 {metadata['kind']} — {metadata['purpose']} "
                     "(* incomplete pairs; service times conditional)", fontsize=11)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(destination / f"fig_e9_{metadata['kind']}.{suffix}", bbox_inches="tight")
        plt.close(fig)
