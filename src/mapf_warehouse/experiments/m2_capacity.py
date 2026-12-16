"""Greedy-only capacity pilot: choose one near-capacity load per map for E5b.

Runs the two greedy rules (no learner) over a grid of arrival rates on the
fresh capacity-pilot seeds, with the same simulator settings as E5 (four
robots, live HMM risk, rolling WHCA*). The selection rule is fixed in code
before any v2 result exists:

- saturation throughput ``mu_hat``: the highest mean measured throughput that
  risk-aware greedy reaches on the grid (tasks per tick);
- near-capacity load: the largest grid rate ``<= UTILISATION * mu_hat``, an
  offered load of about 85% of what the greedy fleet can serve.

``python -m mapf_warehouse.experiments.m2_capacity --write-config`` writes the
case list; ``--run`` replays it in parallel and writes episodes, a per-load
summary and ``selection.json``.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from mapf_warehouse.experiments.config import MAPS, ROOT, EpisodeConfig
from mapf_warehouse.experiments.m2_config import M2Config
from mapf_warehouse.experiments.runner import run_episode
from mapf_warehouse.experiments.storage import (
    atomic_json,
    fingerprint,
    provenance,
    write_csv,
)

UTILISATION = 0.85
SELECTION_POLICY = "risk_aware"
POLICIES = ("nearest", "risk_aware")
GRIDS = {
    "small": (0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28),
    MAPS[0]: (0.008, 0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.024),
    MAPS[1]: (0.008, 0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.024),
}
CONFIG_PATH = ROOT / "configs/experiments/m2_capacity_pilot_v2.json"
OUTPUT = ROOT / "results/paper/m2/capacity-pilot-v2"


def capacity_seeds(root: Path = ROOT) -> tuple[int, ...]:
    protocol = json.loads((root / "configs/experiments/protocol.json").read_text())
    return tuple(protocol["post_hoc_seed_splits"]["capacity_pilot"])


def capacity_cases(seeds: tuple[int, ...], grids: dict = GRIDS,
                   policies: tuple[str, ...] = POLICIES) -> list[EpisodeConfig]:
    """E5 simulator settings (M2Config defaults) on every map x rate x seed x policy."""
    base = M2Config()
    return [base.episode_config(map_name, rate, seed, policy=policy)
            for map_name, rates in grids.items() for rate in rates
            for seed in seeds for policy in policies]


def _run(config_data: dict, root: str) -> dict:
    config = EpisodeConfig(**config_data)
    result = run_episode(config, root=Path(root))
    return {"case_id": fingerprint(config.to_dict())[:16], **config.to_dict(),
            **result["metrics"]}


def summarize(rows: list[dict]) -> list[dict]:
    """Mean metrics per map x policy x rate (complete 700-tick episodes only)."""
    groups = defaultdict(list)
    for row in rows:
        if row["measurement_complete"] in (True, "True"):
            groups[(row["map_name"], row["policy"], float(row["arrival_rate"]))].append(row)
    summary = []
    for (map_name, policy, rate), members in sorted(groups.items()):
        def mean(key, members=members):
            values = [float(m[key]) for m in members if m[key] not in (None, "")]
            return statistics.fmean(values) if values else None

        summary.append({
            "map_name": map_name, "policy": policy, "arrival_rate": rate,
            "episodes": len(members),
            "mean_throughput_per_tick": mean("throughput_per_tick"),
            "mean_backlog_growth_per_tick": mean("measurement_backlog_growth_per_tick"),
            "mean_final_backlog": mean("measurement_backlog"),
            "mean_backlog_area": mean("measurement_backlog_area"),
            "mean_cohort_completion_fraction": mean("cohort_completion_fraction"),
            "mean_service_time_completed": mean("mean_service_time_completed"),
            "mean_episode_wall_seconds": mean("episode_wall_seconds"),
        })
    return summary


def select_near_capacity(summary: list[dict], *, policy: str = SELECTION_POLICY,
                         utilisation: float = UTILISATION) -> dict[str, dict]:
    """Apply the fixed rule to each map; see the module docstring."""
    selection = {}
    for map_name in sorted({row["map_name"] for row in summary}):
        rows = sorted((r for r in summary if r["map_name"] == map_name and r["policy"] == policy),
                      key=lambda r: r["arrival_rate"])
        mu_hat = max(r["mean_throughput_per_tick"] for r in rows)
        eligible = [r["arrival_rate"] for r in rows if r["arrival_rate"] <= utilisation * mu_hat]
        if not eligible:
            raise ValueError(f"no grid rate below {utilisation} x capacity on {map_name}")
        chosen = max(eligible)
        selection[map_name] = {
            "policy": policy, "utilisation_target": utilisation,
            "saturation_throughput_per_tick": mu_hat,
            "near_capacity_arrival_rate": chosen,
            "offered_utilisation": chosen / mu_hat,
            "grid": [r["arrival_rate"] for r in rows],
        }
    return selection


def run_pilot(config_path: Path = CONFIG_PATH, output: Path = OUTPUT, *, workers: int = 1,
              root: Path = ROOT) -> dict:
    cases = [EpisodeConfig(**row) for row in json.loads(config_path.read_text())]
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    order = [fingerprint(case.to_dict())[:16] for case in cases]
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_run, case.to_dict(), str(root)): case_id
                   for case, case_id in zip(cases, order, strict=True)}
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows[futures[future]] = row
            print(f"[{done}/{len(cases)}] {row['map_name']} {row['arrival_rate']} "
                  f"{row['policy']} seed {row['seed']}: {row['status']} "
                  f"({row['episode_wall_seconds']:.1f}s)", flush=True)
    ordered = [rows[case_id] for case_id in order]
    write_csv(output / "episodes.csv", ordered)
    summary = summarize(ordered)
    write_csv(output / "summary.csv", summary)
    selection = select_near_capacity(summary)
    atomic_json(output / "selection.json", selection)
    manifest = {
        "schema_version": 1, "purpose": "pilot",
        "description": "greedy-only capacity pilot on fresh seeds (drop-14)",
        "config": str(config_path.resolve().relative_to(root.resolve())),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "cases": len(cases),
        "statuses": dict(sorted({s: sum(r["status"] == s for r in ordered)
                                 for s in {r["status"] for r in ordered}}.items())),
        "selection_rule": f"largest grid rate <= {UTILISATION} x the highest mean throughput of "
                          f"{SELECTION_POLICY} greedy on the grid",
        "workers": workers, "wall_seconds": perf_counter() - started,
        "provenance": provenance(cases, root),
    }
    atomic_json(output / "manifest.json", manifest)
    return {"manifest": manifest, "selection": selection}


def load_selection(path: Path = OUTPUT / "selection.json") -> dict[str, dict]:
    return json.loads(path.read_text())


def _read_summary(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["arrival_rate"] = float(row["arrival_rate"])
        row["mean_throughput_per_tick"] = float(row["mean_throughput_per_tick"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--select-only", action="store_true",
                        help="recompute selection.json from an existing summary.csv")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    if args.write_config:
        cases = capacity_cases(capacity_seeds())
        args.config.write_text(json.dumps([c.to_dict() for c in cases], indent=2) + "\n")
        print(f"{len(cases)} cases -> {args.config}")
    if args.run:
        result = run_pilot(args.config, args.output, workers=args.workers)
        print(json.dumps(result["selection"], indent=2))
    if args.select_only:
        selection = select_near_capacity(_read_summary(args.output / "summary.csv"))
        atomic_json(args.output / "selection.json", selection)
        print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
