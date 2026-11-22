> **Historical review (2026-11-02):** This records the earlier phases 1–4 audit and interim archive. Later live-simulation and proposal-map results are in `docs/m2_shared_simulation_step6.md` and `docs/end_to_end_step7.md`; the interim ZIP remains a checkpoint, not the current release.

# Submission-readiness review: phases 1–4

Date: 2026-11-02
Repository: `D:\Adi_Boston\proj\mapf-warehouse`

## Phase 1 — Freeze and identify the interim snapshot

The interim ZIP already exists at:

`D:\Adi_Boston\proj\mapf-warehouse-submission-20261102-072728.zip`

- Size: 11,168,388 bytes
- SHA-256: `A11CC198F24355018554778F11D5C1480F4C24D4CF4725E82C0ECBA5D7A8E89D`
- Git branch/commit at review: `master`, `fff7ce1f42dfefd61099306f81334debbfa8ab27` (`Complete Module 1 and Module 3`)
- The archive listing contains the Module 2 source, D7 report, D4–D6 scripts, and saved results.
- The archive is the frozen interim snapshot. This review did not stage or commit repository changes. The live tree has substantial pre-existing unstaged and untracked Module 2 work; those files remain user work.

## Phase 2 — Reconcile Module 2 evaluation evidence

Reviewed `docs/m2_d4_smallmap_comparison.md`, `docs/m2_d5_proposal_map_eval.md`, `docs/m2_d6_risk_comparison.md`, `docs/m2_r2_training_diagnostics.md`, `docs/m2_d7_acceptance.md`, and the referenced result summaries.

- The reward correction is implemented and covered by the recorded full regression in D7: reward is `-unfinished_task_count` per transition, with service time measured separately.
- D4 has three training seeds and ten matched evaluation seeds. Its saved result shows nearest-greedy and learned policies completing the same mean task count, while DQN/Double DQN have longer service times and lower throughput.
- D5 covers both proposal maps, fleet sizes 4/8 and light/heavy loads. All heavy-load runs hit the 300-step cap. These are partial-horizon results and cannot establish a heavy-load policy ranking.
- R2 diagnostics report that extended exploration and potential shaping did not close the learned-policy completion gap. The proposal's learned-policy superiority hypothesis remains unsupported; this is a negative result to report, not a result to recast as a win.

**Phase 2 outcome:** the evidence and claims are reconciled. No new DQN tuning or broad training sweep was run in this review.

## Phase 3 — Check the integrated M1/M2/M3 evidence

The completed D6 run in `results/assignment_experiments/m2_d6_integrated_whca_balanced_risk/` covers both proposal maps and no-risk/HMM/oracle-planner conditions, but only two evaluation seeds, a five-tick arrival window, and a static post-warm-up RiskMap. Its recorded runs drained without planner failures; this is bounded integration evidence, not a general throughput result.

An additional diagnostic was started with five matched seeds, a ten-tick arrival window, 150-step cap, three assignment policies, and all three risk conditions. It wrote only:

`results/assignment_experiments/m2_d6_integrated_whca_expanded/risk_condition_warehouse_a_light.csv`

The warehouse-A file has 45 rows. Each policy/condition uses five seeds; all three conditions have identical task-completion counts. Three of five episodes per policy reach the 150-step cap, with zero planner failures. The run was stopped before warehouse B completed; it has no aggregate summary and is not included as final comparative evidence. It shows that simply extending the arrival window creates truncated episodes under this setup.

**Phase 3 outcome:** integration is verified at the documented D6 scope, while broader integrated evaluation remains open. Do not claim a general risk benefit from either sample.

## Phase 4 — Verify Module 1 and Module 3 acceptance claims

Reviewed `docs/module1_handoff.md`, `docs/m3_d5_proposal_map_benchmark.md`, and `docs/m3_d6_integration_acceptance.md` against their recorded artifacts and stated scopes.

- **Module 1:** accepted for synthetic simulation and integration. The handoff reports C1–C4 metrics and artifacts, while explicitly noting fragile Baum–Welch convergence (one of three restarts converged), synthetic observations, static-risk routing, and no real-sensor validation.
- **Module 3:** accepted for its bounded benchmark and integration scope. D5 covers proposal-map samples and sensitivity runs; D6 verifies conflict-free rolling-planner windows with and without learned risk. These checks do not establish full mission execution, broad statistical benefit, or dynamic-risk performance.
- D7 records a 230-test full regression and scoped Ruff pass on changed integration files. Full-project Ruff has 14 findings in seven unchanged legacy examples. These are recorded results from the existing report; this review did not rerun tests or lint.

**Phase 4 outcome:** M1 and M3 completion claims are supported only within the limitations stated in their reports. They should not be described as real-world or statistically conclusive validation.

## Current handoff

Phases 1, 2, and 4 are complete as snapshot/evidence audits. Phase 3 has a completed bounded acceptance plus the partial diagnostic above; a broader matched integration run remains open. Phases 5 (project documentation) and 6 (final regression, lint, and release ZIP) remain for the later pass.
