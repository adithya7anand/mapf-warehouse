"""Strict matching and explicit missing-case accounting for batch comparisons."""

import json

from mapf_warehouse.experiments.statistics import paired_summary


def compare_results(results: list[dict], *, dimension: str, reference,
                    metric: str = "throughput_per_tick") -> list[dict]:
    groups = {}
    for result in results:
        config = result["config"].copy()
        seed, variant = config.pop("seed"), config.pop(dimension)
        # Policy seed is held fixed or averaged externally; do not pool repeated
        # training runs as if they were independent task-seed replicates.
        key = json.dumps(config, sort_keys=True)
        variants = groups.setdefault(key, {})
        samples = variants.setdefault(variant, {})
        if seed in samples:
            raise ValueError("duplicate seed in a comparison group")
        samples[seed] = result["metrics"]
    comparisons = []
    for group, variants in groups.items():
        baseline = variants.get(reference, {})
        for variant, samples in variants.items():
            if variant == reference:
                continue
            expected = baseline.keys() | samples.keys()
            unusable = sorted(seed for seed in expected if any(
                seed not in rows or not rows[seed].get("measurement_complete")
                or rows[seed].get(metric) is None for rows in (baseline, samples)
            ))
            record = {"group": json.loads(group), "dimension": dimension,
                      "reference": reference, "treatment": variant, "metric": metric,
                      "expected_pairs": len(expected), "unusable_seeds": unusable}
            if unusable or not expected:
                record["status"] = "incomplete_pairs"
            else:
                record.update(paired_summary({s: baseline[s][metric] for s in expected},
                                             {s: samples[s][metric] for s in expected}))
                record["status"] = "ok"
            comparisons.append(record)
    return comparisons
