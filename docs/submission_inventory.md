# Submission readiness inventory

> **Historical inventory (November 21).** The later implementation, experiments
> and release checks supersede the gaps and file dispositions below. Use the
> current checklist in [`completion_plan.md`](completion_plan.md) for remaining
> work; this inventory preserves the earlier audit evidence.

**Audit date:** 2026-11-21  
**Repository:** `D:\Adi_Boston\proj\mapf-warehouse`  
**Proposal:** [`docs/proposal.pdf`](proposal.pdf)

This is a file and evidence inventory for the current working folder. It does not treat older chat summaries or completion labels as proof. Git status was intentionally not inspected; current workspace changes are outside this inventory's scope.

## Preserved checkpoint

The interim archive remains untouched at `D:\Adi_Boston\proj\mapf-warehouse-submission-20261102-072728.zip` (11,168,388 bytes; SHA-256 `A11CC198F24355018554778F11D5C1480F4C24D4CF4725E82C0ECBA5D7A8E89D`). Its listing includes the M2 assignment environment, M2-D7 acceptance document, and balanced-risk M2-D6 results. It is a checkpoint from November 2, not a replacement for the current folder: the current folder also contains later M2 diagnostics, including an incomplete expanded integration run.

## Files and results to carry forward

| Area | Current source of truth / artifacts | Reconciliation notes |
|---|---|---|
| M1 | `docs/module1_handoff.md`; C1 `results/drop3d_baselines/`; C2 `results/hmm_estimation_robustness_m1_c2/`; C3 model and diagnostics `results/hmm_segment_learning_m1_c3/`; C4 `results/m1_c4_learned_routing/`; sparse revalidation `docs/m1_sparse_report_revalidation.md`, `results/m1_sparse_proposal_maps/` | Handoff documents synthetic evidence and limitations. Proposal-map sparse sensing covers both saved M3-D5 mappings, but fewer than 4% of segment-ticks were report-eligible and 0/5 sparse Baum–Welch restarts converged. |
| M2 implementation | `src/mapf_warehouse/assignment/`; `src/mapf_warehouse/simulation/task_generator.py`; `tests/test_task_assignment.py`; `examples/run_assignment_demo.py` | These are implemented files in the current folder; a historical context note below incorrectly describes them as empty. |
| M2 milestone record | `docs/m2_d0_scope_baseline.md` through `docs/m2_d7_acceptance.md`; `docs/m2_r0_baseline_reconciliation.md`, `docs/m2_r1_observation_cache.md`, `docs/m2_r2_training_diagnostics.md` | Read D4-D7 and post-reward-correction evidence as authoritative for current M2 evaluation. R2's earlier gate text predates the correction and is marked historical. |
| M2 experiments | `results/assignment_experiments/m2_d4_multiseed_reward_fix/`; `m2_d5_proposal_maps_reward_fix/`; `m2_d6_integrated_whca_balanced_risk/`; `m2_d7*` and other named M2 directories | `m2_d6_integrated_whca_balanced_risk/` contains matched A/B CSVs and `summary.json`; this is the accepted bounded integration result documented in D7. Keep earlier reward-fix runs for traceability, but do not merge their metrics with corrected-reward results. |
| M2 shared-simulator follow-up | `docs/m2_shared_simulation_step6.md`; runner `examples/run_m2_step6_shared_simulation.py`; artifacts `results/assignment_experiments/m2_step6_shared_simulation/` | Newer live sparse-sensing and congestion-execution evidence on the generated 6×6 map, with one-factor sensitivity profiles and combined stress. It supersedes D7's static warmup snapshot for this scope but does not replace proposal-map evaluation. Two matched seeds; 210 episodes, 3 censored rows at the 250-step cap, and 92 failed planning ticks. |
| End-to-end proposal-map comparison | `docs/end_to_end_step7.md`; runner `examples/run_submission_step7_end_to_end.py`; artifacts `results/end_to_end_step7/` | M1 live sparse reports, M2 RiskAwareGreedy assignment, and M3 rolling WHCA* execution on both proposal maps; 12 matched runs, 35/36 tasks completed, one censored map-1 oracle run, no failed planner windows or position-invariant violations. |
| M2 exploratory partial | `results/assignment_experiments/m2_d6_integrated_whca_expanded/risk_condition_warehouse_a_light.csv` | One CSV, 45 rows, warehouse A only; no warehouse B output or summary. Partial diagnostic only; not a completed or comparable benchmark. |
| M3 | `docs/m3_d0_scope_baseline_audit.md` through `docs/m3_d6_integration_acceptance.md`; `results/m3_d5_proposal_maps/`; `results/m3_d6_integration/rolling_riskmap_acceptance.csv`; congestion execution `docs/m3_congested_execution_step5.md`, `results/m3_congested_execution/` | D5 contains bounded proposal-map/CBS/sensitivity evidence. Step 5 adds two-agent execution with hidden blockage/delay, one scenario set per map, q=0.2, and a bounded risk/window sweep. Risk-weighted ECBS was not completed. D6 validates rolling-window integration, not a full streaming mission. Preserve the reports' failure/runtime limits. |
| Proposal maps | `data/movingai/warehouse-10-20-10-2-1.map` plus 25 scenarios; `warehouse-10-20-10-2-2.map` plus 25 scenarios | 26 files per layout family (one map and 25 `.scen` files). |

The package and test configuration are in `pyproject.toml` and `uv.lock`. Current validation is recorded in `docs/submission_readiness_report.md`: 245 tests pass, scoped Ruff passes on the current integration files, and repository-wide Ruff reports 14 older-example findings. Reproduction commands and outputs are listed in the relevant milestone reports and in `README.md`.

## Stale and incomplete project documentation

- `docs/module2_project_context.md` was last updated November 1 and says M2 files are zero bytes and M2 results were not found. Current source and results contradict those statements. A historical-status banner now marks the note; its original audit content is preserved below the banner. Preserve it for its original audit record, but do not use it as the current M2 inventory.
- `docs/m2_d7_acceptance.md` predates the shared-simulator follow-up and contains older statements that sparse proximity sensing is absent and D6 uses a static risk snapshot. For current live-simulation evidence, use `docs/m2_shared_simulation_step6.md`; the older D7 results remain valid for their separate bounded warmup-snapshot experiment.
- `docs/m2_r2_training_diagnostics.md` contains a gate recommendation written before the corrected backlog-only reward. Its early results/gate are historical; later reward-audit and D4-D7 evidence supersede the gate. A historical-status banner now marks the earlier gate as superseded; the recorded metrics remain available for context.
- `README.md` is now the project entry guide. The architecture, interface contract, and reproduction matrix are also summarized in `docs/architecture.md`, `docs/module_interfaces.md`, and `docs/experiment_plan.md`.
- `src/mapf_warehouse/simulation/metrics.py` and `report_generator.py` are empty (0 bytes). `src/mapf_warehouse/probabilistic/metrics.py` is a separate, nonempty module and must not be confused with simulation metrics.
- Disposition for release: `src/mapf_warehouse/simulation/metrics.py` and `report_generator.py` are empty placeholders with no call sites; do not ship them as functional capabilities. Root-level `apply_csv_fix.py`, `apply_mapf_metrics_fix.py`, `apply_reporting_fix.py`, and `fix_reporting_ruff.py` are one-off mutating patch scripts; `drop1_hmm.md` is an early development note. Preserve all five in the working tree for traceability, but exclude them from the release ZIP.

## Release handling

1. Keep the interim ZIP unchanged as a rollback/checkpoint.
2. Treat the current source and saved files as the working evidence; preserve historical reports and label superseded claims rather than silently rewriting results.
3. Keep incomplete exploratory outputs separate from accepted benchmark directories.
4. Preserve the legacy patch scripts, early note, and empty simulation reporting placeholders in the working tree; exclude them from the release archive because they have no current call sites and are not part of the tested runtime.
5. Final release snapshot: `D:\Adi_Boston\proj\mapf-warehouse-submission-2026-11-21.zip`. It contains the current source, tests, reports, proposal maps/scenarios, and saved results; `.git`, virtual environments, caches, and the excluded legacy files are absent.
