# Drop 7: integrated system experiment (E9)

**Prepared:** 2026-11-25. **Completed:** 2026-11-25. **Branch:** `submission-drops`.
**Status:** **Drop 7 core complete.** All 120 primary and 36 secondary
held-out cases ran from clean source `ed5b3bf`. There were no runner errors,
wall timeouts, unrun cases, committed collisions or measured planning failures.

## Outcomes

1. **The HMM risk map did not raise throughput detectably.** At the higher
   load, HMM risk minus no risk was +0.10 tasks per 100 ticks on Map 1 (95%
   interval [−0.07, 0.27]) and +0.03 on Map 2 ([−0.08, 0.13]). The lower load
   showed no change. The throughput part of the system hypothesis is
   **not supported**.
2. **It changed how robots lost time.** At the higher load, HMM risk cut
   blocked entry attempts by 14% (Map 1) and 28% (Map 2) and movement delays
   by 7% and 11%, lower on all ten seeds each time (sign p = 0.002). On Map 2
   it also cut backlog area by 3.0% (10/10 seeds) and completed-task service
   time by 24.6 ticks (9/10). Planning took 0.8–1.5 ms (about 6%) more per tick.
3. **The current-state oracle is not an upper bound.** Against HMM risk it cut
   delays by a further 7% (Map 1) and 20% (Map 2), but throughput and backlog
   did not differ detectably. On Map 1 its completed-task service time was
   16.4 ticks longer (8/10 seeds). Oracle gaps measure sensitivity to
   information, not the cost of uncertainty.
4. **Task-driven sensing is sparse.** Robots observed 0.62–0.83% of
   segment-ticks in every condition; risk information changed this by at most
   0.03 percentage points. 90% of eligible reports arrived, as the dropout
   prescribes.
5. **The higher load is far beyond capacity.** 30.1 tasks arrived per
   measurement window and 9.2–10.2 were completed, so backlog grew by about
   20 tasks in every condition. Saved robot-ticks are a small share of the
   work (7.8% on Map 2); even if all became useful travel, they would add
   about 0.7 completions per window, near the top of the observed interval.

6. **Focused heavy-load cases (two seeds; descriptive only).** Windowed ECBS
   matched WHCA* throughput and backlog with 42–45% less planning time per
   tick. The three DQN checkpoints completed 28–29% fewer tasks than risk-aware
   greedy on both maps, consistent with Drop 5. Routing risk, not assignment
   risk, removed blocked entries: with HMM risk only in assignment, blocked
   attempts were 28–42% above the full HMM reference; with it only in routing,
   2–6% above. The planner-only oracle gave no consistent gain.

## Held-out run and evidence checks

| Item | Primary | Secondary |
|---|---|---|
| Cases | 120: 37 `complete`, 83 `horizon_reached` | 36: all `horizon_reached` |
| Source | `ed5b3bf`, `source_dirty=false`, final mode, seeds 20000–20009 | `ed5b3bf`, `source_dirty=false`, final mode, seeds 20005–20006 |
| Committed collisions | 0 (21 conflicting moves blocked by execution rules) | 0 (1 conflicting move blocked) |
| Planning failures in measurement | 0 | 0 |
| Stall indicator events | 2 in 120 episodes | 0 |
| Trajectory matching | 40/40 groups `ok` (task arrivals and hidden congestion) | 4/4 groups `ok`, including all DQN repeats |
| Runner seconds | 2,478.7 of 6,300 (longest case 29.0 s) | 707.2 of 1,150 (longest case 26.8 s) |
| Archive rebuild | 5 report files byte-equal from manifest and `episodes.csv` only | 5 report files byte-equal from manifest and `episodes.csv` only |

`complete` means every generated task was delivered by tick 700;
`horizon_reached` is the expected fixed-horizon censoring with unfinished
tasks. The secondary batch's manifest records `git_dirty=true` only because
the new primary results were still untracked; `source_dirty` was false.
Untracked Drop 8–9 paper drafts were set aside (moved under ignored `tmp/`,
then a path-limited `git stash`) while each batch passed its start gate, and
restored byte-for-byte afterwards. They are not experiment inputs.

## Primary results at the higher load

Means over ten seeds; full tables, every metric and all three pairwise
contrasts are in [`primary-v1/report/`](../results/paper/e9/primary-v1/report/).

| Map, risk | Completions / 100 ticks | Backlog area | Completed service (ticks) | Blocked attempts | Delays | Planning ms per tick |
|---|---:|---:|---:|---:|---:|---:|
| Map 1, none | 1.60 | 8,834.1 | 282.1 | 535.0 | 164.5 | 14.3 |
| Map 1, HMM | 1.70 | 8,677.9 | 277.8 | 462.1 | 153.0 | 15.1 |
| Map 1, oracle | 1.67 | 8,865.2 | 294.2 | 456.6 | 142.7 | 14.5 |
| Map 2, none | 1.53 | 9,409.9 | 322.7 | 597.1 | 163.2 | 24.5 |
| Map 2, HMM | 1.57 | 9,125.6 | 298.2 | 427.0 | 145.3 | 25.9 |
| Map 2, oracle | 1.65 | 9,102.2 | 305.1 | 392.4 | 115.8 | 25.0 |

Paired differences (treatment − reference; 95% seed bootstrap interval;
seeds lower/higher/tied; exact sign p):

| Contrast, higher load | Map 1 | Map 2 |
|---|---|---|
| HMM − none, throughput per tick | +0.0010 [−0.0007, 0.0027]; 2/4/4; p = .69 | +0.0003 [−0.0008, 0.0013]; 2/4/4; p = .69 |
| HMM − none, backlog area | −156.2 [−325.1, 8.8]; 7/3; p = .34 | −284.3 [−411.2, −169.9]; 10/0; p = .002 |
| HMM − none, completed service | −4.3 [−14.1, 5.4]; 6/4; p = .75 | −24.6 [−38.6, −8.4]; 9/1; p = .02 |
| HMM − none, blocked attempts | −72.9 [−111.9, −36.7]; 10/0; p = .002 | −170.1 [−206.2, −135.7]; 10/0; p = .002 |
| HMM − none, delays | −11.5 [−16.4, −6.9]; 10/0; p = .002 | −17.9 [−24.8, −11.5]; 10/0; p = .002 |
| oracle − HMM, throughput per tick | −0.0003 [−0.0022, 0.0013]; 3/3/4; p = 1 | +0.0008 [0.0000, 0.0020]; 0/2/8; p = .50 |
| oracle − HMM, backlog area | +187.3 [−88.9, 492.1]; 3/7; p = .34 | −23.4 [−159.2, 113.8]; 5/5; p = 1 |
| oracle − HMM, completed service | +16.4 [3.0, 30.7]; 2/8; p = .11 | +6.9 [−1.5, 16.0]; 3/7; p = .34 |
| oracle − HMM, delays | −10.3 [−16.4, −4.2]; 8/2; p = .11 | −29.5 [−35.4, −23.6]; 10/0; p = .002 |

At the lower load (2.8 measured arrivals per episode), throughput did not
change. On Map 2, HMM risk cut blocked attempts by 30% (p = .04), delays by
18% (p = .008) and backlog area by 37.5 task-ticks (p = .04); Map 1 showed no
detectable HMM effect. Completed-service means at the lower load use the 8–9
seeds with completions; their pairs are labelled incomplete in the report.
Tests are exploratory and unadjusted for multiplicity.

## Focused heavy-load results (secondary)

Two seeds (20005–20006) per map at the higher load; DQN averages its three
training checkpoints within each seed. Each variant changes one factor from
the HMM/risk-aware-greedy/WHCA* reference of this batch. With two seeds the
smallest sign-test p is 0.5, so these are descriptive comparisons; full
paired tables are in [`secondary-v1/report/`](../results/paper/e9/secondary-v1/report/).

| Variant | Map 1: completions / 100 ticks | Map 1: backlog area | Map 1: blocked | Map 2: completions / 100 ticks | Map 2: backlog area | Map 2: blocked | Planning ms per tick (Map 1 / Map 2) |
|---|---:|---:|---:|---:|---:|---:|---|
| HMM reference | 1.92 | 9,533.5 | 417.0 | 1.58 | 10,424.5 | 401.5 | 15.2 / 25.9 |
| Windowed ECBS | 1.92 | 9,507.0 | 452.5 | 1.58 | 10,443.5 | 429.0 | 8.3 / 15.1 |
| Nearest greedy | 1.83 | 9,533.5 | 441.5 | 1.58 | 10,308.5 | 408.0 | 15.2 / 26.0 |
| DQN (3 checkpoints) | 1.36 | 10,179.3 | 284.0 | 1.14 | 10,825.2 | 258.5 | 14.3 / 24.7 |
| HMM risk in assignment only | 2.00 | 9,531.0 | 532.5 | 1.50 | 10,673.5 | 572.0 | 14.3 / 24.7 |
| HMM risk in routing only | 1.83 | 9,533.5 | 441.5 | 1.58 | 10,308.5 | 408.0 | 15.1 / 25.7 |
| Planner-only oracle | 2.08 | 9,243.0 | 449.5 | 1.58 | 10,493.5 | 391.0 | 14.8 / 25.0 |

- **HMM risk in routing only is nearest greedy by construction.** Risk-aware
  greedy with zero assignment risk ranks robots by distance alone. All
  non-timing outputs of the two variants are identical on all four map/seed
  pairs, which confirms the reduction and the run determinism; only wall-clock
  planning times differ. The grid therefore contains five distinct contrasts.
- **DQN** delivered 8.2 and 6.8 tasks per window against 11.5 and 9.5 for the
  reference, with larger backlog areas (+645.8 and +400.7) on both seeds. Its
  robots also recorded fewer blocked attempts and delays; the lower completion
  count makes this an outcome of doing less work, not evidence of safer routes.
- **Windowed ECBS** matched the reference's mean throughput on both maps (on
  Map 1 the two seeds moved in opposite directions) and changed backlog area
  by less than 0.3%, while planning 6.9 ms (Map 1) and 10.8 ms (Map 2) less
  per tick on both seeds.
- **Risk location:** assignment-only risk raised blocked attempts by 115.5 and
  170.5 over the reference (both seeds), so assignment risk alone does not
  avoid blocked cells. Routing-only risk was within 24.5 and 6.5.
- **Planner-only oracle:** throughput +0.17 tasks per 100 ticks on Map 1 and 0
  on Map 2; backlog area −290.5 on Map 1 and +69.0 on Map 2. No consistent
  benefit over the HMM reference.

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

## Runtime and budget

| Stage | Runner seconds |
|---|---:|
| Primary pilot (seed 9000, 12 cases) | 292.0 |
| Secondary pilot (seed 9000, 18 cases) | 399.6 |
| Primary held-out (120 cases) | 2,478.7 |
| Secondary held-out (36 cases) | 707.2 |
| **Metered total** | **3,877.6 (64.6 minutes)** |

The primary study used 2,770.7 seconds (46.2 minutes) of its 2-hour allocation
and the focused study 1,106.8 seconds (18.4 minutes) of its 0.5-hour
allocation. The two final batches ran one after the other, not overlapped,
so their planning times are not inflated by a parallel batch. No held-out
outcome changed a setting, seed, model or checkpoint.

Report-only regeneration (no simulation):

```bash
uv run python -m mapf_warehouse.experiments e9 --stage report \
  --output results/paper/e9/primary-v1
uv run python -m mapf_warehouse.experiments e9 --stage report --kind secondary \
  --output results/paper/e9/secondary-v1
```

## Limits

The secondary comparison has only two task seeds and cannot support strong
claims, and its routing-only risk variant duplicates nearest greedy. The
higher load is far above the capacity of four robots, so throughput is
capacity-bound; loads near capacity were not tested. Small-map DQN transfer is
not proposal-map training. Lower-load runs contain few tasks; service-time
means condition on completion. The integrated studies use the dense-trained
M1 C3 model. Finite windows, current-state oracle heuristics and the stall
diagnostic are not stability, optimality or deadlock proofs. The report
figures label maps as `M1`/`M2`; the paper draws its own figure with map names.

## Git handoff

On Nov 25 the user approved the Drop 7 source/config commit, both held-out
runs and the results commit. Source, configurations, pilots and methods are
in `ed5b3bf`. This results commit adds `primary-v1`, `secondary-v1` and the
updated documents. Per-case logs stay local (ignored). Nothing is merged,
tagged or pushed.
