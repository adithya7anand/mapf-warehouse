"""Rebuild E5b report tables from the committed episode/decision archive.

The temporary copy needs no ignored case journals. Report provenance is checked
by audit_e5b.py; here it is the only JSON field allowed to change on regeneration.
"""

import json
import shutil
import tempfile
from pathlib import Path

from mapf_warehouse.experiments.m2_e5b import OUTPUT, report


def main():
    with tempfile.TemporaryDirectory(prefix="mapf-e5b-report-") as temporary:
        destination = Path(temporary) / "e5b"
        destination.mkdir()
        for name in ("manifest.json", "episodes.csv", "decisions.csv"):
            shutil.copy2(OUTPUT / name, destination / name)
        report(destination, plots=False)
        count = 0
        for rebuilt in sorted((destination / "report").iterdir()):
            original = OUTPUT / "report" / rebuilt.name
            if rebuilt.suffix == ".json":
                a, b = json.loads(original.read_text()), json.loads(rebuilt.read_text())
                if rebuilt.name == "gate.json":
                    a.pop("report_provenance")
                    b.pop("report_provenance")
                if a != b:
                    raise ValueError(f"regenerated JSON differs: {rebuilt.name}")
            elif rebuilt.read_bytes() != original.read_bytes():
                raise ValueError(f"regenerated table differs: {rebuilt.name}")
            count += 1
        print(f"All {count} E5b report files reproduce from the committed archive.")


if __name__ == "__main__":
    main()
