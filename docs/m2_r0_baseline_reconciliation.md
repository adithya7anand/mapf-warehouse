> **Historical snapshot (2026-11-01):** This reconciles the state at the beginning of M2 work. It is not a current Git/worktree report; later M2 implementation and submission-readiness evidence are indexed in `docs/submission_inventory.md`.

# M2-R0 — Current baseline and scope reconciliation

**Date:** 2026-11-01  
**Repository:** `D:\Adi_Boston\proj\mapf-warehouse`  
**Branch / HEAD:** `master` / `fff7ce1f42dfefd61099306f81334debbfa8ab27` (`Complete Module 1 and Module 3`)

## Preserved working state

The working tree already contains M2 implementation changes and artifacts. At the start of R0, `git status --short` showed 10 modified tracked files and untracked M2 docs, examples, experiment results, and `src/mapf_warehouse/assignment/environment.py`; there were no staged changes. This note does not replace the prior D0 historical baseline and no existing changes were staged, reset, or overwritten.

## Fresh validation

- Full regression: **220 passed in 1.87s**.
- M2-scoped Ruff: **passed** for assignment sources, task generation, assignment tests, and M2 examples.
- `git diff --check`: exit code 0; Git emitted line-ending conversion warnings for the existing modified files.
- Commands used:
  - `uv run --offline --no-sync pytest -q -p no:cacheprovider --basetemp C:\Users\admin\Documents\Codex\m2r0_pytest`
  - `uv run --offline --no-sync ruff check src/mapf_warehouse/assignment src/mapf_warehouse/simulation/task_generator.py tests/test_task_assignment.py examples/run_assignment_demo.py examples/run_m2_d3_dqn_smoke.py examples/run_m2_d4_smallmap_comparison.py examples/run_m2_d5_proposal_map_eval.py examples/run_m2_d6_risk_comparison.py`

## Reconciled M2 scope

The existing D0–D7 implementation, reports, and artifacts are retained as the measured baseline. They establish working task assignment, greedy and learned policies, DQN/Double-DQN smoke training, and limited proposal-map and risk-condition evaluations. The reported learning results do **not** establish that DQN beats greedy; the D4/D5 reports record collapse or weaker performance. D5 evaluates assignment on proposal maps using the abstract movement model; it does not integrate M3 rolling WHCA*/ECBS execution. D6 risk evaluation is limited to warehouse_a at light load with four seeds. Consequently, the D7 “complete” status means complete only for the bounded documented scope. It is not evidence that all proposal hypotheses or end-to-end M2+M3 throughput have been validated.

## R0 gate

**Pass for baseline freeze and reconciliation.** The current repository state and validation results are recorded; prior work is preserved; completion claims are qualified by their documented scope. Proceed to M2-R1 observation-cost benchmarking and safe caching.
