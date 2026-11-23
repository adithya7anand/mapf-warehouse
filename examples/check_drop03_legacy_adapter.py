"""Isolate the pre-Drop-2 WHCA adapter in a diagnostic process; no source edits."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mapf_warehouse.assignment.environment as environment_module
from mapf_warehouse.experiments.config import ROOT, EpisodeConfig
from mapf_warehouse.experiments.runner import run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/drop03-legacy-adapter.json")
    output = parser.parse_args().output
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    source = subprocess.check_output(
        ["git", "show", "3a1da4e:src/mapf_warehouse/algorithms/whca_star.py"], cwd=ROOT,
    ).decode()
    with TemporaryDirectory(prefix="mapf-legacy-") as temporary:
        module_path = Path(temporary) / "whca_star.py"
        module_path.write_text(source)
        spec = importlib.util.spec_from_file_location("mapf_drop03_legacy_whca", module_path)
        legacy = importlib.util.module_from_spec(spec)
        sys.modules[legacy.__name__] = legacy
        spec.loader.exec_module(legacy)
    config = EpisodeConfig(**json.loads(
        (ROOT / "configs/experiments/drop03_historical_check.json").read_text(),
    )[0])
    current = environment_module.plan_whca_window
    try:
        environment_module.plan_whca_window = legacy.plan_whca_window
        result = run_episode(config)
    finally:
        environment_module.plan_whca_window = current
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "purpose": "Isolate historical WHCA adapter behavior using the same current harness",
        "legacy_revision": "3a1da4e",
        "legacy_module_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "config": config.to_dict(), "metrics": result["metrics"],
    }, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
