# Drop 7: integrated system experiment (E9)

**Prepared:** 2026-11-25. **Branch:** `submission-drops`.
**Status:** Implementation and validation pilots verified. **Not complete:**
source/config commit approval and the final held-out studies remain pending.

## Implemented and reviewable

- The `e9` CLI runs the existing shared simulator and frozen-grid batch runner,
  preserving timeout, resume, provenance, input hashing and final-mode gates.
- The original 120-case primary grid is unchanged as a set. Its ordering now
  interleaves maps and loads within seeds. No setting was retuned after Drops 5–6.
- The 36-case secondary grid adds heavy-load comparisons on both maps with
  windowed ECBS, nearest greedy, all three selected DQN training seeds,
  assignment-only HMM risk, planner-only HMM risk and planner-only oracle.
- The evaluation-only full-system oracle was already implemented in Drop 3.
  New tests extend its isolation checks to both HMM location ablations.
- Every episode records net measurement-backlog growth and compact arrival/
  hidden-state trajectory hashes. Reports audit matching across full episodes.
- Archive-safe all-metric tables retain missing measurements, undefined
  completed-service means, failures and unrun cases. Paired seed bootstrap
  intervals average DQN training repeats before inference; missing repeats
  invalidate that seed for the metric. Partial-pair intervals are labelled.
- The primary and secondary PNG/PDF figures use the same paired tables.
  See [methods and reproduction commands](system_experiments.md).

## Checks

**405 tests pass; repository-wide Ruff passes.** Nine new E9 tests cover the
frozen grids and checkpoint completeness, numeric paired references, nested
training repeats, missing-repeat invalidation, duplicate rejection, failure/
undefined-value accounting, exogenous mismatch detection, backlog conservation,
archive-only report rebuilding and the CLI figure smoke test. The existing
shared-harness test now verifies both new information-location ablations.

All ten unique map/scenario/mapping/model/checkpoint inputs are already tracked.
The final source/config commit must still include the new code and JSON grids.
No code, configuration or model is committed by this preparation step.

## Validation pilot

Primary: [12 cases](../results/paper/e9/primary-pilot-v1/), one validation seed
(9000), both maps, both loads and all three conditions. Secondary:
[18 cases](../results/paper/e9/secondary-pilot-v1/), the same validation seed,
both maps and all nine focused cases at higher load. These pilots are for
execution, matching, runtime and report validation, not independent evidence
of superiority. The earlier Drop 3 pilots already calibrated the loads.

All **30/30 cases** completed the full 700-tick trajectory and 600-tick
measurement window (`horizon_reached`, expected censoring). There were no
runner errors, wall timeouts, unrun cases, measured committed collisions or
planning-failure ticks. All four primary and two secondary matching groups
passed the task-arrival and hidden-congestion trace audit.

| Stage | Cases | Runner seconds | Mean projection for final grid | Final cap |
|---|---:|---:|---:|---:|
| Primary pilot | 12 | 292.0 | 2,920.2 s (48.7 min), 120 cases | 6,300 s |
| Secondary pilot | 18 | 399.6 | 799.3 s (13.3 min), 36 cases | 1,150 s |

The pilots consumed **691.7 seconds (11.5 minutes)**. Multiplying the maximum
observed case time by each full grid gives 3,952.2 and 1,067.7 seconds, also
inside the reserved final caps. These are one-validation-seed projections,
not guarantees. Pilot batches overlapped on the same machine; their summed
runner times are conservatively charged. The caps preserve the 2-hour primary
and 0.5-hour focused allocations even if each pilot had exhausted its allowance.
Machine-readable projections are in [pilot_budget.json](../results/paper/e9/pilot_budget.json).

Primary lower-load cases generated seven tasks and ended with 2–5 unfinished;
higher-load cases generated 37 and ended with 27–29 unfinished. This reinforces
the need to report backlog and completed-service censoring rather than claim
steady-state stability. No pilot outcome changed a load, model or seed choice.

Both PNGs were visually inspected. Archive checks rebuilt five artifacts per
batch (three CSVs, summary JSON and PNG) byte-for-byte using only `episodes.csv`
and the manifest; PDFs also regenerated, excluding timestamp metadata from
byte comparison. The checks are saved in each report's `archive_regeneration.json`.
One review correction made a partial third case unable to hide mismatched
complete traces; its mixed-completion regression passes, and both pilot reports
regenerate unchanged. This changed reporting only, not simulation or study settings.
No held-out E9 case has run.

## Remaining gate and limits

The [completion plan](completion_plan.md) says to present reviewed changes and
ask before staging or local commits. The [experiment protocol](experiment_budget.md)
requires committed source/configs/inputs before final execution. Prior approval
covers Drops 1–6, not this new Drop 7 source/config commit. Once approved, run
the exact 120-case primary and 36-case secondary grids, retain every outcome,
write the final analysis and update this acceptance record before the results
commit. Do not call Drop 7 complete until that evidence exists.

The secondary comparison has only two task seeds and cannot support strong
claims. Small-map DQN transfer is not proposal-map training. Lower-load runs
contain few tasks; service-time means condition on completion. Finite windows,
current-state oracle heuristics and the stall diagnostic are not stability,
optimality or deadlock proofs. No merge, tag or push is included in this work.
