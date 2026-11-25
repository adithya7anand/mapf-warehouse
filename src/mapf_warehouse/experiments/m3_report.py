"""E6–E8 tables, audits and figures from one M3 study directory.

Units of inference: an E6/E7 live instance is (map, scenario file, congestion
seed); an E8 instance is (map, seed, window, fleet). Comparisons are paired on
these units. A missing, capped or failed outcome suppresses inference for its
cell and is listed; it is never silently dropped. Ratios against CBS are
conditional on CBS proving an optimum within its limits.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mapf_warehouse.experiments.m3_study import read_table
from mapf_warehouse.experiments.plotting import STYLE, plot_paired_differences
from mapf_warehouse.experiments.statistics import paired_summary
from mapf_warehouse.experiments.storage import atomic_json, write_csv

LABELS = {"ca_star": "CA*", "whca_star": "WHCA*", "ecbs": "Windowed ECBS",
          "ecbs_full_trip": "Full-trip ECBS", "cbs": "CBS"}
COLORS = {"ca_star": "#555555", "whca_star": "#2364aa", "ecbs": "#c0392b",
          "ecbs_full_trip": "#8c6d31", "cbs": "#1e8449"}
CONDITION_STYLE = {"no_risk": "-", "hmm_risk": "--", "oracle_risk": ":"}
E6_CONTRASTS = (
    (("ca_star", "no_risk"), ("whca_star", "no_risk")),
    (("ca_star", "no_risk"), ("ecbs", "no_risk")),
    (("whca_star", "no_risk"), ("ecbs", "no_risk")),
    (("whca_star", "no_risk"), ("whca_star", "hmm_risk")),
    (("ecbs", "no_risk"), ("ecbs", "hmm_risk")),
    (("whca_star", "hmm_risk"), ("ecbs", "hmm_risk")),
    (("whca_star", "no_risk"), ("whca_star", "oracle_risk")),
    (("ecbs", "no_risk"), ("ecbs", "oracle_risk")),
    (("whca_star", "hmm_risk"), ("whca_star", "oracle_risk")),
    (("ecbs", "hmm_risk"), ("ecbs", "oracle_risk")),
)
E6_METRICS = ("sum_of_costs", "soc_over_lower_bound", "planning_seconds_mean",
              "blocked_move_attempts", "movement_delays", "nonfree_occupancy_robot_ticks")
SWEEP_METRICS = ("sum_of_costs", "planning_seconds_mean", "planning_seconds_total",
                 "planner_calls", "blocked_move_attempts", "movement_delays",
                 "planned_wait_robot_ticks", "stall_events")


def _value(text):
    if text is None or text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        try:
            return json.loads(text)
        except ValueError:
            return text


def _rows(path: Path) -> list[dict]:
    return [{k: _value(v) for k, v in row.items()} for row in read_table(path)]


def _unit(row: dict) -> tuple:
    return (row["map_name"], int(row["scenario"]), int(row["seed"]))


def _metric(row: dict, metric: str):
    """Completed episodes only: counts from a capped or failed run grow with its length."""
    if row.get("status") != "complete":
        return None
    value = row.get(metric)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _paired(reference: dict, treatment: dict, metric: str) -> dict:
    """Paired treatment − reference over identical units; incomplete pairs are explicit."""
    units = sorted(reference.keys() | treatment.keys())
    unusable = [list(u) for u in units if u not in reference or u not in treatment
                or _metric(reference[u], metric) is None or _metric(treatment[u], metric) is None]
    record = {"metric": metric, "expected_pairs": len(units), "unusable_units": unusable}
    if unusable or not units:
        return {**record, "status": "incomplete_pairs"}
    a = {u: _metric(reference[u], metric) for u in units}
    b = {u: _metric(treatment[u], metric) for u in units}
    summary = paired_summary(a, b)
    reference_mean = float(np.mean(list(a.values())))
    return {**record, "status": "ok", "reference_mean": reference_mean,
            "treatment_mean": float(np.mean(list(b.values()))),
            "relative_change": summary["mean_difference"] / reference_mean if reference_mean else None,
            **summary}


def e6_tables(live: list[dict]) -> tuple[list[dict], list[dict]]:
    rows = [r for r in live if r["study"] == "E6"]
    summary = []
    groups = defaultdict(list)
    for row in rows:
        for scope in (row["map_name"], "both"):
            groups[(scope, int(row["fleet"]), row["planner"], row["condition"])].append(row)
    for (scope, fleet, planner, condition), group in sorted(groups.items()):
        statuses = Counter(r["status"] for r in group)
        complete = [r for r in group if r["status"] == "complete"]
        summary.append({
            "scope": scope, "fleet": fleet, "planner": planner, "condition": condition,
            "planned": len(group), "complete": len(complete),
            "success_rate": len(complete) / len(group), "statuses": dict(statuses),
            **{f"mean_{m}": _mean(_metric(r, m) for r in group) for m in (
                "sum_of_costs", "soc_over_lower_bound", "makespan", "ticks",
                "planning_seconds_mean", "planning_seconds_p95", "planning_seconds_max",
                "planner_calls", "planner_failures", "movement_delays",
                "blocked_move_attempts", "execution_conflicts", "planned_wait_robot_ticks",
                "stall_events", "stalled_robot_steps", "max_no_progress_streak",
                "nonfree_occupancy_robot_ticks", "episode_wall_seconds")},
            "sd_sum_of_costs": float(np.std([_metric(r, "sum_of_costs") for r in complete], ddof=1))
            if len(complete) > 1 else None,
            "total_planner_failures": sum(int(r.get("planner_failures") or 0) for r in group),
            "total_stall_events": sum(int(r.get("stall_events") or 0) for r in group),
            "max_no_progress_streak_all_runs": max(int(r.get("max_no_progress_streak") or 0)
                                                   for r in group),
            "timed_out_planning_calls": sum(r.get("timed_out_planning_call_seconds") is not None
                                            for r in group),
            "total_committed_collisions": sum(int(r.get("committed_vertex_collisions") or 0)
                                              + int(r.get("committed_edge_swap_collisions") or 0)
                                              for r in group),
        })
    comparisons = []
    by_cell = defaultdict(dict)
    for row in rows:
        for scope in (row["map_name"], "both"):
            by_cell[(scope, int(row["fleet"]), row["planner"], row["condition"])][_unit(row)] = row
    scopes = sorted({k[0] for k in by_cell})
    fleets = sorted({k[1] for k in by_cell})
    for scope in scopes:
        for fleet in fleets:
            for reference, treatment in E6_CONTRASTS:
                if (scope, fleet, *reference) not in by_cell or (scope, fleet, *treatment) not in by_cell:
                    continue
                for metric in E6_METRICS:
                    comparisons.append({
                        "scope": scope, "fleet": fleet, "reference": "/".join(reference),
                        "treatment": "/".join(treatment),
                        **_paired(by_cell[(scope, fleet, *reference)],
                                  by_cell[(scope, fleet, *treatment)], metric)})
    return summary, comparisons


def e7_sweep_table(live: list[dict], config: dict) -> list[dict]:
    fleet = config["sweep_fleet"]
    e7 = [r for r in live if r["study"] == "E7"]
    units = {_unit(r) for r in e7}
    default, zero = defaultdict(dict), defaultdict(dict)
    for row in live:
        if row["study"] != "E6" or int(row["fleet"]) != fleet or _unit(row) not in units:
            continue
        if row["condition"] == "hmm_risk":
            default[row["planner"]][_unit(row)] = row
        elif row["condition"] == "no_risk":
            zero[row["planner"]][_unit(row)] = row
    levels = defaultdict(dict)
    for row in e7:
        levels[(row["planner"], row["factor"], float(row["level"]))][_unit(row)] = row
    for planner, rows in zero.items():
        if planner in ("whca_star", "ecbs"):
            levels[(planner, "risk_weight", 0.0)] = rows
    table = []
    for (planner, factor, level), rows in sorted(levels.items()):
        for scope in ("both", *sorted({u[0] for u in rows})):
            subset = {u: r for u, r in rows.items() if scope in ("both", u[0])}
            reference = {u: r for u, r in default[planner].items() if scope in ("both", u[0])}
            base = {"scope": scope, "planner": planner, "factor": factor, "level": level,
                    "planned": len(subset),
                    "complete": sum(r["status"] == "complete" for r in subset.values()),
                    "statuses": dict(Counter(r["status"] for r in subset.values())),
                    "reference_complete": sum(r["status"] == "complete" for r in reference.values())}
            for metric in SWEEP_METRICS:
                table.append({**base, **_paired(reference, subset, metric)})
    return table


def _risk_only(stuck: dict) -> bool:
    """The stuck robot cycles alone with risk and reaches its goal alone without it."""
    with_risk, without = stuck.get("alone_replay_with_risk"), stuck.get("alone_replay_without_risk")
    return bool(with_risk and without and with_risk["status"] == "cycle"
                and without["status"] == "complete")


def e7_static_tables(static: list[dict]) -> tuple[list[dict], dict]:
    rows = [r for r in static if r.get("planner")]
    for row in rows:  # pilot-v1 used the earlier field names
        row.setdefault("first_wait_excluded", row.get("wait_deferral_excluded"))
        row.setdefault("lone_arrival_guaranteed", row.get("window_progress_guaranteed"))
    table = []
    groups = defaultdict(list)
    for row in rows:
        groups[(row["planner"], row["risk_weight"], row["risk_wait_penalty"])].append(row)
    for (planner, beta, eta), group in sorted(groups.items()):
        stuck = [s for r in group for s in (r.get("stuck_robots") or [])]
        windows = [s for s in stuck if s.get("alone_with_risk") and s.get("alone_without_risk")]
        cycles = [r for r in group if r["status"] == "cycle"]
        table.append({
            "planner": planner, "risk_weight": beta, "risk_wait_penalty": eta,
            "instances": len(group), "complete": sum(r["status"] == "complete" for r in group),
            "statuses": dict(Counter(r["status"] for r in group)),
            "cycle_kinds": dict(Counter((r.get("cycle") or {}).get("kind") for r in cycles)),
            "max_beta_risk_range": max(float(r["risk_spread"]) for r in group),
            "first_wait_excluded_all": all(r["first_wait_excluded"] for r in group),
            "lone_arrival_guaranteed_all": all(r["lone_arrival_guaranteed"] for r in group),
            "mean_sum_of_costs": _mean(r.get("sum_of_costs") for r in group
                                       if r["status"] == "complete"),
            "stuck_robots": len(stuck),
            "stuck_cycle_alone_with_risk_only": sum(_risk_only(s) for s in stuck),
            "stuck_lone_window_no_progress": sum(not s["alone_with_risk"]["window_progress"]
                                                 for s in windows),
            "stuck_lone_first_moves_all_wait": sum(s["alone_with_risk"]["committed_all_wait"]
                                                   for s in windows),
            "mean_wall_seconds": _mean(r.get("wall_seconds") for r in group),
        })
    window_rows = [r for r in rows if r["planner"] != "ecbs_full_trip"]
    guaranteed = [r for r in window_rows if r["lone_arrival_guaranteed"]]
    unguarded = [r for r in window_rows if not r["lone_arrival_guaranteed"]]
    window_cycles = [r for r in window_rows if r["status"] == "cycle"]
    check = {
        "failed_jobs": [{"map_name": r["map_name"], "scenario": r.get("scenario"),
                         "status": r.get("status")} for r in static if not r.get("planner")],
        "runs": len(rows), "window_runs": len(window_rows),
        "guaranteed_window_runs": len(guaranteed),
        "guaranteed_window_runs_not_complete": sum(r["status"] != "complete" for r in guaranteed),
        "unguaranteed_window_runs": len(unguarded),
        "unguaranteed_window_cycles": sum(r["status"] == "cycle" for r in unguarded),
        "window_cycles": len(window_cycles),
        "window_cycles_with_risk_only_lone_cycle": sum(
            any(_risk_only(s) for s in r.get("stuck_robots") or []) for r in window_cycles),
        "full_trip_runs": sum(r["planner"] == "ecbs_full_trip" for r in rows),
        "full_trip_complete": sum(r["planner"] == "ecbs_full_trip" and r["status"] == "complete"
                                  for r in rows),
    }
    return table, check


def e8_tables(small: list[dict]) -> tuple[list[dict], dict]:
    rows = [r for r in small if r.get("planner")]
    instances = defaultdict(dict)
    for row in rows:
        key = (row["map_name"], int(row["seed"]), int(row["window"]), int(row["fleet"]))
        label = row["planner"] if row["planner"] != "ecbs_full_trip" else f"ecbs_full_trip@{row['ecbs_weight']}"
        instances[key][label] = row
    table = []
    labels = sorted({label for runs in instances.values() for label in runs if label != "cbs"})
    fleets = sorted({k[3] for k in instances})
    violations = {"ratio_below_one": 0, "full_trip_bound_exceeded": 0}
    for fleet in fleets:
        keys = [k for k in instances if k[3] == fleet]
        solved = [k for k in keys if instances[k].get("cbs", {}).get("status") == "complete"]
        interacting = sum(instances[k]["cbs"]["sum_of_costs"] > instances[k]["cbs"]["free_flow_lower_bound"]
                          for k in solved)
        for label in labels:
            ratios = []
            for k in solved:
                run = instances[k].get(label)
                if run and run["status"] == "complete":
                    ratio = run["sum_of_costs"] / instances[k]["cbs"]["sum_of_costs"]
                    ratios.append(ratio)
                    violations["ratio_below_one"] += ratio < 1 - 1e-9
                    if label.startswith("ecbs_full_trip@"):
                        violations["full_trip_bound_exceeded"] += ratio > float(label.split("@")[1]) + 1e-9
            complete_all = sum(instances[k].get(label, {}).get("status") == "complete" for k in keys)
            unsolved = [k for k in keys if k not in solved]
            table.append({
                "fleet": fleet, "planner": label, "instances": len(keys),
                "cbs_solved": len(solved), "cbs_interacting": interacting,
                "complete": complete_all,
                "complete_on_cbs_solved": len(ratios),
                "complete_on_cbs_unsolved": sum(instances[k].get(label, {}).get("status") == "complete"
                                                for k in unsolved),
                "statuses": dict(Counter(instances[k].get(label, {}).get("status") for k in keys)),
                "ratio_mean": _mean(ratios), "ratio_median": float(np.median(ratios)) if ratios else None,
                "ratio_p90": float(np.quantile(ratios, 0.9)) if ratios else None,
                "ratio_max": max(ratios) if ratios else None,
                "fraction_above_one": sum(r > 1 + 1e-9 for r in ratios) / len(ratios) if ratios else None,
                "mean_seconds": _mean(instances[k].get(label, {}).get("planning_seconds_total") for k in keys),
            })
    cbs_rows = [instances[k]["cbs"] for k in instances if "cbs" in instances[k]]
    failed = [{"map_name": r["map_name"], "seed": r.get("seed"), "window": r.get("window"),
               "status": r.get("status")} for r in small if not r.get("planner")]
    return table, {"instances": len(instances), "failed_jobs": failed,
                   "cbs_statuses": dict(Counter(r["status"] for r in cbs_rows)), **violations}


def audit(output: Path, manifest: dict, live: list[dict]) -> dict:
    digests = defaultdict(list)
    for row in live:
        if isinstance(row.get("hidden_digests"), dict):
            digests[_unit(row)].append(row["hidden_digests"])
    mismatches = 0
    compared = 0
    for runs in digests.values():
        common = set.intersection(*(set(d) for d in runs))
        for key in common:
            compared += 1
            mismatches += len({d[key] for d in runs}) > 1
    seconds = defaultdict(float)
    for job in manifest["jobs"]:
        seconds[f"{job['parameters']['study']}_{job['parameters']['kind']}"] += sum(
            a.get("wall_seconds", 0) for a in job["attempts"])
    return {
        "jobs": len(manifest["jobs"]),
        "job_statuses": dict(Counter(job["status"] for job in manifest["jobs"])),
        "job_statuses_by_kind": {kind: dict(Counter(j["status"] for j in manifest["jobs"]
                                                    if j["parameters"]["kind"] == kind))
                                 for kind in ("live", "static", "small")},
        "committed_collisions": sum(int(r.get("committed_vertex_collisions") or 0)
                                    + int(r.get("committed_edge_swap_collisions") or 0) for r in live),
        "prevented_execution_conflicts": sum(int(r.get("execution_conflicts") or 0) for r in live),
        "hidden_digest_groups": len(digests), "hidden_digest_checkpoints_compared": compared,
        "hidden_digest_mismatches": mismatches,
        "runner_seconds": manifest.get("runner_seconds"),
        "runner_seconds_by_study_kind": dict(seconds),
        "source_commit": manifest["provenance"]["git_commit"],
        "source_dirty": manifest["provenance"]["source_dirty"],
        "purpose": manifest["purpose"],
    }


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


MAP_LABELS = {"warehouse-10-20-10-2-1": "Map 1 (warehouse-10-20-10-2-1)",
              "warehouse-10-20-10-2-2": "Map 2 (warehouse-10-20-10-2-2)"}
CONDITION_MARKERS = {"no_risk": "o", "hmm_risk": "s", "oracle_risk": "^"}


def plot_e6(live: list[dict], path: Path) -> None:
    """Per-map panels; points are instance means, bars span the instance minimum to maximum."""
    rows = [r for r in live if r["study"] == "E6"]
    maps = sorted({r["map_name"] for r in rows})
    fleets = sorted({int(r["fleet"]) for r in rows})
    series = sorted({(r["planner"], r["condition"]) for r in rows},
                    key=lambda s: (list(LABELS).index(s[0]), list(CONDITION_MARKERS).index(s[1])))
    panels = (("success", "Success rate"), ("planning_seconds_mean", "Planning time per call (s)"),
              ("soc_over_lower_bound", "SOC / free-flow bound (completed)"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(maps), 3, figsize=(10.5, 3.1 * len(maps)), squeeze=False)
        for row_index, name in enumerate(maps):
            for column, (field, label) in enumerate(panels):
                axis = axes[row_index][column]
                for offset, (planner, condition) in enumerate(series):
                    xs, means, lows, highs = [], [], [], []
                    for fleet in fleets:
                        cell = [r for r in rows if r["map_name"] == name and int(r["fleet"]) == fleet
                                and (r["planner"], r["condition"]) == (planner, condition)]
                        values = ([float(r["status"] == "complete") for r in cell] if field == "success"
                                  else [v for v in (_metric(r, field) for r in cell) if v is not None])
                        if not values:
                            continue
                        xs.append(fleets.index(fleet) + 0.06 * (offset - (len(series) - 1) / 2))
                        means.append(float(np.mean(values)))
                        spread = field != "success"
                        lows.append(means[-1] - min(values) if spread else 0.0)
                        highs.append(max(values) - means[-1] if spread else 0.0)
                    if xs:
                        axis.errorbar(xs, means, yerr=[lows, highs], color=COLORS[planner],
                                      linestyle=CONDITION_STYLE[condition],
                                      marker=CONDITION_MARKERS[condition], markersize=4,
                                      capsize=2, linewidth=1,
                                      label=f"{LABELS[planner]}, {condition.replace('_', ' ')}")
                axis.set_xticks(range(len(fleets)), [str(k) for k in fleets])
                axis.set_xlabel("Robots (k)")
                axis.set_ylabel(label)
                if field == "success":
                    axis.set_ylim(-0.05, 1.05)
                if field == "planning_seconds_mean":
                    axis.set_yscale("log")
                axis.set_title(MAP_LABELS.get(name, name), fontsize=8)
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=4, fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
        fig.suptitle("E6: means over instances; bars show the instance minimum to maximum; "
                     "time and SOC use completed episodes", fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        _save(fig, path)


def plot_e7_sweeps(table: list[dict], path: Path, *, default: str = "E6 default") -> None:
    rows = sorted({(r["planner"], r["factor"], r["level"]) for r in table if r["scope"] == "both"})
    metrics = ("sum_of_costs", "planning_seconds_mean", "planning_seconds_total",
               "blocked_move_attempts", "planned_wait_robot_ticks")
    names = ("SOC", "Time/call", "Total planning", "Blocked tries", "Planned waits")
    lookup = {(r["planner"], r["factor"], r["level"], r["metric"]): r for r in table if r["scope"] == "both"}
    grid = np.full((len(rows), len(metrics)), np.nan)
    text = [["" for _ in metrics] for _ in rows]
    for i, key in enumerate(rows):
        for j, metric in enumerate(metrics):
            record = lookup.get((*key, metric))
            if record and record["status"] == "ok" and record.get("relative_change") is not None:
                grid[i, j] = 100 * record["relative_change"]
                text[i][j] = f"{grid[i, j]:+.0f}%"
            elif record and record["status"] == "ok":
                text[i][j] = f"{record['mean_difference']:+.1f}"
            else:
                text[i][j] = "n/a"
    with plt.rc_context(STYLE):
        fig, axis = plt.subplots(figsize=(7.2, 0.32 * len(rows) + 1.2))
        limit = np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 1.0
        image = axis.imshow(np.clip(grid, -limit, limit), cmap="RdBu_r", vmin=-limit, vmax=limit,
                            aspect="auto")
        for i in range(len(rows)):
            for j in range(len(metrics)):
                axis.text(j, i, text[i][j], ha="center", va="center", fontsize=6)
        complete = {(r["planner"], r["factor"], r["level"]): (r["complete"], r["planned"])
                    for r in table if r["scope"] == "both"}
        axis.set_yticks(range(len(rows)), [
            f"{LABELS[p]}: {f.replace('_', ' ')}={lv:g} ({complete[(p, f, lv)][0]}/{complete[(p, f, lv)][1]})"
            for p, f, lv in rows], fontsize=6)
        axis.set_xticks(range(len(metrics)), names, fontsize=7)
        axis.grid(False)
        fig.colorbar(image, ax=axis, label="Paired change vs. default (%)")
        axis.set_title(f"E7: one-factor changes vs. {default}; k=8, hmm risk", fontsize=8)
        fig.tight_layout()
        _save(fig, path)


def plot_e7_static(table: list[dict], path: Path) -> None:
    planners = [p for p in ("whca_star", "ecbs", "ecbs_full_trip") if any(r["planner"] == p for r in table)]
    betas = sorted({r["risk_weight"] for r in table})
    etas = sorted({r["risk_wait_penalty"] for r in table})
    inside = [b for b in betas if all(r["lone_arrival_guaranteed_all"] for r in table
                                      if r["risk_weight"] == b)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(planners), figsize=(3.2 * len(planners), 2.7), squeeze=False)
        for axis, planner in zip(axes[0], planners, strict=True):
            grid = np.full((len(etas), len(betas)), np.nan)
            cells = {(r["risk_wait_penalty"], r["risk_weight"]): r for r in table if r["planner"] == planner}
            for i, eta in enumerate(etas):
                for j, beta in enumerate(betas):
                    r = cells.get((eta, beta))
                    if r is None:
                        axis.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="#777777")
                        continue
                    grid[i, j] = r["complete"] / r["instances"]
                    axis.text(j, i, f"{r['complete']}/{r['instances']}", ha="center", va="center",
                              fontsize=7, color="white" if grid[i, j] > 0.6 else "black")
            axis.imshow(grid, cmap="Greens", vmin=0, vmax=1, origin="lower", aspect="auto")
            if inside and len(inside) < len(betas):
                axis.axvline(betas.index(max(inside)) + 0.5, color="#333333", linestyle="--",
                             linewidth=1)
            axis.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
            axis.set_yticks(range(len(etas)), [f"{e:g}" for e in etas])
            axis.set_xlabel("Risk weight beta")
            axis.set_ylabel("Wait penalty eta")
            axis.grid(False)
            axis.set_title(f"{LABELS[planner]}: completed runs", fontsize=8)
        fig.suptitle("Static replay; dashed line: right of it, beta*(max-min risk) >= 1 "
                     "(no lone-robot arrival guarantee)", fontsize=7)
        fig.tight_layout()
        _save(fig, path)


def plot_e8(table: list[dict], small: list[dict], path: Path) -> None:
    rows = [r for r in small if r.get("planner")]
    instances = defaultdict(dict)
    for row in rows:
        key = (row["map_name"], int(row["seed"]), int(row["window"]), int(row["fleet"]))
        label = row["planner"] if row["planner"] != "ecbs_full_trip" else f"ecbs_full_trip@{row['ecbs_weight']}"
        instances[key][label] = row
    labels = [lab for lab in ("ca_star", "whca_star", "ecbs") + tuple(
        sorted({lab for runs in instances.values() for lab in runs if lab.startswith("ecbs_full_trip")}))
        if any(lab in runs for runs in instances.values())]
    fleets = sorted({k[3] for k in instances})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(2.3 * len(labels), 2.8), sharey=True,
                                 squeeze=False)
        for axis, label in zip(axes[0], labels, strict=True):
            data = []
            for fleet in fleets:
                ratios = [runs[label]["sum_of_costs"] / runs["cbs"]["sum_of_costs"]
                          for k, runs in instances.items() if k[3] == fleet
                          and runs.get("cbs", {}).get("status") == "complete"
                          and runs.get(label, {}).get("status") == "complete"]
                data.append(ratios or [np.nan])
            base = label.split("@")[0]
            axis.boxplot(data, positions=range(len(fleets)), widths=0.6, showfliers=True,
                         flierprops={"markersize": 2})
            for index, ratios in enumerate(data):
                jitter = np.random.default_rng(index).uniform(-0.15, 0.15, len(ratios))
                axis.scatter(index + jitter, ratios, s=4, color=COLORS[base], alpha=0.5, zorder=3)
            axis.set_xticks(range(len(fleets)), fleets)
            axis.set_xlabel("Robots (k)")
            title = LABELS[base] + (f" w={label.split('@')[1]}" if "@" in label else "")
            axis.set_title(title, fontsize=8, pad=10)
            completed = {r["fleet"]: r for r in table if r["planner"] == label}
            for index, fleet in enumerate(fleets):
                info = completed.get(fleet)
                if info:
                    axis.text(index, 1.0, f"{info['complete_on_cbs_solved']}/{info['cbs_solved']}",
                              transform=axis.get_xaxis_transform(), ha="center", va="bottom",
                              fontsize=5)
        axes[0][0].set_ylabel("SOC / CBS optimum")
        fig.suptitle("E8: suboptimality on CBS-solved small windows "
                     "(annotation: planner complete / CBS solved)", fontsize=8)
        fig.tight_layout()
        _save(fig, path)


def summarize_m3(output: Path, *, plots: bool = False) -> Path:
    """Write report/ tables, audit JSON and (optionally) PNG/PDF figures."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    config = manifest["config"]
    report = output / "report"
    report.mkdir(exist_ok=True)
    live = _rows(output / "live.csv")
    static = _rows(output / "static.csv")
    small = _rows(output / "small.csv")
    e6_summary, e6_comparisons = e6_tables(live)
    sweep = e7_sweep_table(live, config)
    static_table, static_check = e7_static_tables(static)
    e8_table, e8_check = e8_tables(small)
    write_csv(report / "e6_summary.csv", e6_summary)
    write_csv(report / "e6_comparisons.csv", e6_comparisons)
    write_csv(report / "e7_sweeps.csv", sweep)
    write_csv(report / "e7_static.csv", static_table)
    write_csv(report / "e8_suboptimality.csv", e8_table)
    atomic_json(report / "report.json", {
        "audit": audit(output, manifest, live), "e7_static_check": static_check,
        "e8_check": e8_check,
    })
    if plots:
        if e6_summary:
            plot_e6(live, report / "fig_m3_e6_scaling")
            pairs = {f"{c['scope']} k={c['fleet']}: {c['treatment']} vs {c['reference']}": c
                     for c in e6_comparisons if c["status"] == "ok" and c["metric"] == "sum_of_costs"
                     and c["scope"] != "both"}
            if pairs:
                plot_paired_differences(pairs, report / "fig_m3_e6_soc_pairs",
                                        metric="Sum of costs (ticks)")
        if sweep:
            plot_e7_sweeps(sweep, report / "fig_m3_e7_sweeps", default=(
                f"w={config['window_size']}, h={config['commit_steps']}, "
                f"ECBS weight {config['ecbs_weight']:g}, beta={config['risk_weight']:g}"))
        if static_table:
            plot_e7_static(static_table, report / "fig_m3_e7_static")
        if e8_table:
            plot_e8(e8_table, small, report / "fig_m3_e8_suboptimality")
    return report
