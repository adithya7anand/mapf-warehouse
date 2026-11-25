# Drop 6: routing experiments (M3 E6–E8)

**Prepared:** 2026-11-24. **Branch:** `submission-drops`.
**Status:** source, tests, two validation pilots and the frozen configuration
are ready for review. The held-out study has **not** run. It needs the local
source/config commit first (see the handoff at the end).

## Implemented scope

The [methods](m3_experiments.md) and
[frozen configuration](../configs/experiments/m3_study.json) define the study.

- `python -m mapf_warehouse.experiments m3` runs three job types under one
  budget, with resumable manifests, per-job attempts and source/input hashes.
  `--stage report` rebuilds tables and figures from the saved CSV files.
- **E6/E7 live episodes** run one-shot MovingAI instances in the shared hidden
  congestion simulator: sparse M1 reports, a 20-tick warm-up, entries into
  blocked cells rejected, congested entries delayed with probability 0.2, and
  the shared collision rules. CA\*, rolling WHCA\* and rolling windowed ECBS
  plan from the observed positions.
- **E7 static replay** repeats the historical D5-C4 two-robot runs on the
  corrected planners. A repeated controller state is a proven cycle of that
  deterministic controller. Each stuck robot is also replayed alone, with and
  without risk.
- **E8** compares CA\*, full-trip ECBS (three weights) and both rolling planners
  with CBS on seeded 12 × 24 windows of the proposal maps, with nested fleets
  of 2–6 robots.
- The final mode refuses uncommitted source, a configuration that does not
  match a committed JSON file, and non-reserved seeds. Jobs run in this order:
  static and small jobs first, then live instances with the maps interleaved.
  A budget cut therefore removes the last instances from both maps evenly.

No planner algorithm changed in this drop.

**Independent review (before any held-out run).** A separate read of the new
code found no defect in the live execution order, the resolver, cycle
detection, the cost definition or the two bounds. It found two medium issues,
both fixed:

- A run that reached its cap could not finish in final mode. The cap is now a
  runner setting, as in the shared harness: an explicit larger cap on resume
  runs the jobs left as `not_run_budget`. The interrupted-job allowance for
  static jobs now counts the 20 runs that exist, not 24.
- Count metrics were paired even when one run was capped, so a longer run
  looked worse only because it was longer. All comparisons and summary means
  now use completed runs; failure counts use all runs.

Minor fixes: a timed-out planning call is now recorded, failed static and E8
jobs are listed in the report checks, and two document sentences were
corrected. Pilot v2 ran before these fixes. They change budget handling,
report aggregation and timeout bookkeeping only. The executors, job grid and
seeds are unchanged, and neither pilot had a planning timeout. Both pilot
reports were rebuilt with the fixed report code.

## Validation evidence

- **396 tests pass** (30 new M3 tests); repository-wide Ruff passes.
- New tests cover: the configuration's seed and scenario separation; the job
  grid; agreement with the historical D5 instance selection; seeded, connected
  and nested small windows; equality with the shared environment's movement
  resolver on 200 random cases; matched hidden congestion and zero committed
  collisions in live episodes; CBS optimality against an exhaustive joint-state
  search; the E8 ratio invariants; budget exhaustion; the final-mode gate; and
  capped runs being excluded from every paired metric; resuming with a larger
  cap; and a CLI smoke run under 30 seconds.
- Two property tests check the bounds in the methods on random grids, for
  WHCA\* and windowed ECBS: the arrival bound (80 grids each, random `w`, `h`,
  `eta`) and the first-wait bound (120 grids each).

### Pilot v1 (validation seeds, 68 jobs, 610.4 runner-seconds)

The first pilot used scenario file 21, seed 9000, static scenarios 21–22 and
E8 seeds 9000–9002. 67 jobs completed and one live sweep run reached the
1,000-tick cap. There were no committed collisions. Hidden congestion matched
across all runs of each instance.

- **Static replication.** All 32 window runs inside the arrival bound
  (`beta ≤ 1`) completed. 30 of the 32 window runs outside it cycled. With
  `eta = 0` the cycles kept every robot still. With `eta = 1.3` they moved
  robots back and forth. All 16 full-trip ECBS runs completed. This result
  led to the lone-robot replay diagnostic. A check of only one window showed
  progress for most stuck robots with `eta = 1.3`, yet those robots cycled:
  every plan kept the risky crossing in the part of the window that is never
  executed.
- **Live risk weight.** On the pilot instances (k = 8), `beta = 5` raised the
  sum of costs by about 160% and `beta = 2` by 25–34% against the default
  `beta = 0.3`. `beta = 0` raised it by about 9–10%, with about 26% more
  blocked entry attempts. These are two pilot units, not held-out evidence.
- **Window 4.** One windowed-ECBS run with `w = 4` reached the cap. Seven of
  eight robots reached their goals; one made no progress for 892 ticks. This
  is a multi-robot case outside the scope of the lone-robot bounds.
- **E8.** CBS solved 56 of 60 pilot instances within 5,000 nodes. In a
  separate check, unsolved cases stayed unsolved with 100,000 nodes, although
  every pair of their robots was solvable alone. No ratio was below 1, and
  full-trip ECBS stayed inside its weight.

Design changes made from pilot v1, before any held-out run: an `oracle_risk`
condition was added to E6 as an information-sensitivity check; the lone-robot
replay diagnostic was added; the job order was changed for budget safety; E8
kept 12 × 24 windows (denser 8 × 16 and 10 × 16 windows left more instances
without a CBS reference and showed the same gap pattern).

### Pilot v2 (final code, validation seeds)

Pilot v2 (`results/paper/m3/pilot-v2`) ran the final code on the same
validation inputs: 76 jobs in **636.1 runner-seconds**. 75 jobs completed.
The same `w = 4` windowed-ECBS run reached the cap again; the instance,
seed and planner are unchanged, so the live run repeated exactly. There were
no committed collisions, and all 9 shared congestion checkpoints matched.
E8 repeated pilot v1 exactly (56 of 60 instances with a CBS reference).

- **Static replication with the lone-robot replay:** all 32 window runs inside
  the arrival bound completed. 30 of the 32 window runs outside it cycled. In
  **all 30 cycles**, a stuck robot also cycles when replayed alone with risk,
  and reaches its goal when replayed alone without risk. The risk costs alone
  cause the cycle; the second robot is not needed. All 16 full-trip ECBS
  runs completed.
- **Oracle condition:** all oracle runs completed. On these single pilot
  instances, oracle risk gave the lowest sum of costs in every map and fleet
  cell (for example 418 against 510 without risk, map 2, k = 4). These are
  four pilot units, not held-out evidence.

## Frozen held-out design and projected runtime

| Study | Jobs | Content |
|---|---:|---|
| E7 static replay | 10 | 2 maps × scenario files 1–5; 20 planner/`beta`/`eta` runs each |
| E8 small windows | 100 | 2 maps × seeds 20000–20009 × 5 windows; 5 fleets × 7 planner runs each |
| E6 live | 280 | 2 maps × 10 instances × k ∈ {4, 8} × 7 planner/condition pairs |
| E7 live sweeps | 160 | 2 maps × 5 instances × 16 one-factor levels (k = 8) |

Pilot v2 timing per held-out unit: about 207 seconds per E6 instance (both
maps and fleets), 377 seconds per E7 instance, 7.4 seconds per static job
and 1.9 seconds per E8 window. This projects about **4,220 seconds
(70 minutes)** for the held-out study. The study cap is 5,600 seconds. With
the 1,246.5 pilot seconds, the metered Drop 6 total cannot exceed 6,846.5
seconds (114.1 minutes) of the 2-hour allocation. If the cap is reached,
the remaining live jobs are marked `not_run_budget`, and the cut falls
evenly on both maps. Development checks and short tests are outside the
budget, as in the earlier drops.

## Local commit gate

The completion plan requires the reviewed changes to be presented and
approved before local commits. The final mode also requires committed source
and configuration before held-out execution. The proposed sequence is:

1. `drop-06: add live routing studies and freeze validated protocol`. This
   commit holds the source, tests, configurations, both pilots and these
   documents.
2. Run `configs/experiments/m3_study.json` with `--purpose final` into
   `results/paper/m3/heldout-v1`, under `caffeinate -i` so that sleep cannot
   trigger the wall-clock timers.
3. `drop-06: record routing study results and close acceptance`. This commit
   holds the held-out results and the updated documents.

No merge, tag or push is part of this sequence.
