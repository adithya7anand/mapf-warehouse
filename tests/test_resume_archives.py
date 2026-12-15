"""Resuming an archive must never erase its surviving compact evidence."""

from dataclasses import replace

import pytest

from mapf_warehouse.experiments.config import EpisodeConfig
from mapf_warehouse.experiments.m1_config import smoke_config as m1_config
from mapf_warehouse.experiments.m1_study import run_study as run_m1
from mapf_warehouse.experiments.m3_config import smoke_config as m3_config
from mapf_warehouse.experiments.m3_study import run_study as run_m3
from mapf_warehouse.experiments.storage import run_batch


@pytest.mark.parametrize("family", ["batch", "m1", "m3"])
def test_resume_refuses_missing_terminal_results_without_rewriting_archive(tmp_path, monkeypatch,
                                                                         family):
    output = tmp_path / family
    if family == "batch":
        config = [replace(EpisodeConfig(), measurement_steps=5, max_steps=5)]
        runner = run_batch
    elif family == "m1":
        config, runner = m1_config(), run_m1
    else:
        config, runner = m3_config(), run_m3
        from mapf_warehouse.experiments import m3_study
        jobs = m3_study.jobs_for(config, final=False)
        monkeypatch.setattr(m3_study, "jobs_for", lambda *_args, **_kwargs: [
            next(j for j in jobs if j["parameters"]["kind"] == "small")])
    manifest = runner(config, output, purpose="smoke")
    cases = manifest["cases"] if family == "batch" else manifest["jobs"]
    case = next(c for c in cases if c["status"] in ("complete", "horizon_reached"))
    attempt = case["attempts"][-1]
    result = (output / attempt["directory"] / "result.json" if family == "batch"
              else output / attempt["result"])
    result.unlink()  # As when detailed logs are removed after compact tables are exported.
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="resume needs local case logs"):
        runner(config, output, purpose="smoke", resume=True)

    after = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert after == before
