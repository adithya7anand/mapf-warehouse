# Submission readiness assessment

> **Superseded.** Remaining work is tracked in
> [`completion_plan.md`](completion_plan.md). Paths starting with `D:\` refer
> to the Windows machine this assessment was written on.

**Assessment date:** 2026-11-21  
**Repository:** `D:\Adi_Boston\proj\mapf-warehouse`  
**Evidence basis:** current source, reports, experiment outputs, and the full
test/lint commands recorded below. This is a bounded research-project
submission assessment, not a claim of real-warehouse validation.

## Status by module

| Area | Current status | Evidence | Remaining gaps |
|---|---|---|---|
| M1 — probabilistic estimation | Implemented and integrated for synthetic simulation | C1–C4 handoff; sparse proposal-map revalidation; live M1 updates in Step 7 | Sparse reports cover less than 1% of segment-ticks. Sparse Baum–Welch had 0/5 converged restarts at the sampled settings. The operational model artifact was learned from denser synthetic segment logs; real sensor calibration and held-out real data are absent. |
| M2 — task assignment | Implemented; bounded policy comparisons complete | D4/D5 corrected-reward comparisons; 210-run shared-simulation sensitivity grid; D7 integration record | DQN and Double-DQN underperform greedy service/assignment-delay results in the current samples. Learned-policy superiority is not established. Step 6 had 3 censored rows from one matched high-delay/oracle scenario and 92 failed planning ticks across 210 runs. |
| M3 — routing | Implemented and benchmarked on both proposal maps | D5 map benchmarks, CBS references, congestion execution, M1 risk adapter, Step 7 WHCA* missions | Risk-weighted ECBS under congestion was not completed due runtime. Congestion execution and end-to-end evidence use small scenario/seed counts; results are descriptive. |
| End-to-end | Live M1 + M2 + M3 pipeline exercised on both proposal maps | 12 runs in `results/end_to_end_step7/` | 35/36 tasks completed; one map-1 oracle mission hit the 500-tick cap with one task active. Only two seeds and one greedy assignment policy were used. |

## Step 7 results in brief

Both proposal maps used four robots, live sparse reports, the C3 HMM model,
RiskAwareGreedy assignment, rolling WHCA*, and hidden movement blockage/delay.
Each map/condition used the same two seeds and task streams. The HMM-risk
condition had lower mean mission ticks than no-risk on both maps in this
sample. The oracle condition was similar to HMM on map 2 and had the single
censored run on map 1. Two seeds do not support a general risk-benefit or
significance claim. Full configuration, sensor coverage, metrics, and
per-episode outcomes are in [`end_to_end_step7.md`](end_to_end_step7.md).

## Validation

Most recent full regression after the shared-simulation and end-to-end work:

```powershell
uv run --offline --no-sync pytest -q -p no:cacheprovider
```

Result: **245 passed**. Scoped Ruff passed on the changed M2 environment,
assignment tests, and Step 6/7 runners. Repository-wide Ruff was also run:

```powershell
.\.venv\Scripts\ruff.exe check .
```

It reports **14 findings in seven older experiment scripts**, covering
implicit string concatenation, loop-variable binding, `zip`/`pairwise`, and
dictionary iteration. These files are outside the Step 6/7 implementation;
the warnings are documented rather than silently ignored. Scoped lint and
the exact repository-wide findings should be rechecked against the release
tree.

## Readiness decision

The repository now has reproducible evidence for all three modules and a live
cross-module pipeline on the proposal maps. It is suitable for a carefully
scoped course submission that reports the negative DQN result, sparse-M1
limitations, small sample sizes, the censored end-to-end episode, and known
lint findings. It is not ready for claims that the learned assignment policy
beats greedy, that sparse HMM estimates are calibrated for real warehouse
sensors, or that routing gains are statistically established.

The final validation passed and a fresh release archive was created from the
current folder at `D:\Adi_Boston\proj\mapf-warehouse-submission-2026-11-21.zip`.
Do not ship the November 2 interim archive as the final snapshot. The empty
simulation metrics/reporting placeholders and one-off root patch scripts are
unused and were excluded from the release archive; they remain in the working
tree for traceability. See
[`submission_inventory.md`](submission_inventory.md) and the README for the
file-level inventory and reproduction commands.
