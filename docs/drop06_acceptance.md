# Drop 6: routing experiments (M3 E6–E8)

**Prepared:** 2026-11-24. **Completed:** 2026-11-25. **Branch:** `submission-drops`.
**Status:** **Drop 6 bounded core complete.** All 550 held-out jobs ran from
clean source `2e2f82c`. 543 completed and 7 live episodes reached the
1,000-tick cap. There were no errors, wall-clock timeouts or unrun jobs.

## Outcomes

1. **Planner choice changes runtime, not path cost, on the proposal maps.**
   Without risk, CA\*, WHCA\* and windowed ECBS produced sums of costs within
   1.6% of each other, and most instances were identical. Windowed ECBS planned
   fastest: 12.5 ms per call against 19.2 ms (WHCA\*) and 22.0 ms (CA\*) with
   4 robots, and 17.4 / 38.1 / 60.7 ms with 8 robots. CA\* time grew most with
   fleet size.
2. **A small risk weight helps; a large one fails.** With `beta = 0.3`, the
   live M1 estimate lowered the WHCA\* sum of costs by 8.2% (4 robots) and
   6.3% (8 robots), with about a quarter fewer blocked entry attempts. The
   current true state (oracle) gave no detectable further gain at this weight.
   `beta = 2` raised the cost by 27–30% in all 10 sweep instances. `beta = 5`
   left 1 (WHCA\*) and 3 (ECBS) of 10 runs capped; the completed runs cost about
   three times the default.
3. **The historical high-`beta` failure is explained.** The finite window has no
   risk in its terminal cost, so a robot can postpone a risky crossing without
   limit. A lone robot with fixed risk always arrives when
   `beta * (rho_max - rho_min) < 1` (proof in the [methods](m3_experiments.md)).
   On the historical D5 instances, all 80 window runs inside this bound
   completed, and 76 of the 80 outside it cycled. Every stuck robot also
   cycles when replayed alone with risk, and arrives alone without risk.
   Windowed ECBS fails in the same way as WHCA\*. Full-trip ECBS completed
   every run.
4. **Small instances: cost near optimal, but rolling planners can cycle.** When
   they finish, the planners are on average within 7% of the CBS optimum. In
   dense 12 × 24 windows the rolling planners cycle even without risk: WHCA\*
   in 18 and windowed ECBS in 23 of 100 instances with 6 robots. Full-trip
   ECBS (weight 1.5) solved all 500 instances.
5. **The 25-node ECBS cap can stall a robot.** Three of the 80 risk-aware
   windowed-ECBS E6 episodes, all on one map-1 instance, left one robot short
   of its goal for more than 800 ticks while the planner returned no window.

These results support the routing trade-off part of the proposal only in a
bounded form. A small risk weight reduces executed cost and blocked attempts
under live congestion. Risk-aware windowed routing is not safe for every
weight, and on dense instances completion, not path cost, separates the
planners.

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
  match a committed JSON file, and non-reserved seeds. Static and small jobs
  run first; live instances interleave the maps, so a budget cut would fall on
  both maps evenly.

No planner algorithm changed in this drop.

## Validation before the held-out run

- **396 tests pass** (30 new M3 tests); repository-wide Ruff passes. New tests
  cover seed and scenario separation, the job grid, the historical D5 instance
  selection, the small windows, equality with the shared movement resolver on
  200 random cases, matched congestion and zero committed collisions, CBS
  optimality against an exhaustive joint-state search, the E8 invariants, the
  exclusion of capped runs from paired metrics, budget handling, the final-mode
  gate and a CLI smoke run under 30 seconds. Two property tests check the
  arrival bound (80 grids per planner) and the first-wait bound (120 grids).
- **Pilot v1** (validation seeds, 68 jobs, 610.4 runner-seconds) showed the
  static failure pattern and the live `beta` effects. It led to the oracle
  condition, the lone-robot replay diagnostic and a budget-safe job order.
  E8 kept 12 × 24 windows; denser windows left more instances without a CBS
  reference.
- **Pilot v2** (final executors, 76 jobs, 636.1 runner-seconds) completed 75
  jobs. The one cap repeated a pilot-v1 `w = 4` windowed-ECBS run exactly.
  In all 30 static cycles, the stuck robot cycled alone with risk and arrived
  alone without it.
- **Independent review.** A separate read found no defect in the live
  execution order, the resolver, cycle detection, the cost definition or the
  two bounds. Two medium issues were fixed before the held-out run: a capped
  budget could not be extended in final mode, and count metrics were paired
  even when one run was capped. Minor fixes recorded timed-out planning calls,
  listed failed static/E8 jobs and corrected two document sentences. These
  changed budget handling, report aggregation and bookkeeping only.

## Held-out run and evidence checks

| Item | Result |
|---|---|
| Jobs | 550: 10 static, 100 E8, 280 E6, 160 E7 sweep |
| Status | 543 `complete`, 7 `step_cap` (live); no `error`, timeout or `not_run_budget` |
| Source | `2e2f82c`, clean; final mode; held-out seeds 20000–20009 |
| Committed collisions | 0 (64 conflicting attempts prevented by the execution rules) |
| Shared congestion | 93 checkpoints in 20 instance groups; 0 mismatches |
| E8 invariants | no ratio below 1; full-trip ECBS never above its weight |
| Report rebuild | 11 CSV/JSON/PNG files rebuilt byte for byte from the committed CSVs and manifest, without case logs (PDF timestamps excluded) |

Map 1 is `warehouse-10-20-10-2-1`; map 2 is `warehouse-10-20-10-2-2`. Full
per-map tables and every paired comparison are in
[`results/paper/m3/heldout-v1/report/`](../results/paper/m3/heldout-v1/report/).

## E6: scaling under live congestion

Both maps, 20 instances per fleet size. Means use completed episodes; the
95th percentile is the nearest-rank value per episode, averaged.

| k | Planner | Risk | Complete | Mean SOC | SOC / free-flow bound | ms per call (mean / p95) | Blocked tries | Delays |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 4 | CA\* | none | 20/20 | 522.1 | 1.474 | 22.0 / 32.2 | 126.4 | 39.1 |
| 4 | WHCA\* | none | 20/20 | 520.6 | 1.470 | 19.2 / 21.0 | 125.5 | 39.0 |
| 4 | WHCA\* | M1 | 20/20 | 477.8 | 1.346 | 19.9 / 23.0 | 88.3 | 30.3 |
| 4 | WHCA\* | oracle | 20/20 | 484.2 | 1.364 | 19.5 / 22.0 | 88.6 | 26.4 |
| 4 | Windowed ECBS | none | 20/20 | 519.1 | 1.465 | 12.5 / 17.6 | 126.0 | 39.0 |
| 4 | Windowed ECBS | M1 | 20/20 | 475.6 | 1.341 | 12.5 / 17.6 | 88.2 | 30.2 |
| 4 | Windowed ECBS | oracle | 19/20 | 476.3 | 1.353 | 12.7 / 17.7 | 88.2 | 25.9 |
| 8 | CA\* | none | 20/20 | 988.5 | 1.492 | 60.7 / 114.6 | 235.9 | 71.3 |
| 8 | WHCA\* | none | 20/20 | 990.5 | 1.495 | 38.1 / 43.3 | 238.1 | 71.4 |
| 8 | WHCA\* | M1 | 20/20 | 928.0 | 1.402 | 39.0 / 45.5 | 180.1 | 57.5 |
| 8 | WHCA\* | oracle | 20/20 | 925.3 | 1.398 | 38.3 / 43.9 | 162.8 | 49.0 |
| 8 | Windowed ECBS | none | 20/20 | 975.1 | 1.463 | 17.4 / 22.4 | 235.0 | 71.3 |
| 8 | Windowed ECBS | M1 | 19/20 | 922.9 | 1.374 | 18.7 / 24.9 | 183.8 | 57.7 |
| 8 | Windowed ECBS | oracle | 19/20 | 913.5 | 1.357 | 18.5 / 23.7 | 165.1 | 48.6 |

Paired comparisons over 20 instances (treatment − reference; bootstrap 95%
interval; instances lower/higher; exact sign-test p):

| Comparison | k = 4 | k = 8 |
|---|---|---|
| WHCA\*: M1 − no risk, SOC | −42.9 (−8.2%) [−56.7, −27.9]; 18/2; p = .0004 | −62.5 (−6.3%) [−87.2, −38.0]; 17/3; p = .0026 |
| Windowed ECBS: M1 − no risk, SOC | −43.6 (−8.4%) [−56.1, −31.2]; 18/2; p = .0004 | incomplete (one capped instance) |
| WHCA\*: oracle − no risk, SOC | −36.4 (−7.0%) [−51.6, −21.4]; 16/4; p = .012 | −65.2 (−6.6%) [−91.0, −41.8]; 18/2; p = .0004 |
| WHCA\*: oracle − M1, SOC | +6.5 (+1.4%) [−5.9, 20.2]; 9/11; p = .82 | −2.8 (−0.3%) [−19.9, 13.9]; 11/8, 1 tie; p = .65 |
| WHCA\*: M1 − no risk, blocked tries | −37.3 (−29.7%); 17/3; p = .0026 | −58.1 (−24.4%); 17/3; p = .0026 |
| WHCA\* − CA\*, no risk, SOC | −1.5 (−0.3%); 17 ties; p = 1 | +2.1 (+0.2%); 13 ties; p = .45 |
| Windowed ECBS − WHCA\*, no risk, SOC | −1.5 (−0.3%); 19 ties; p = 1 | −15.4 (−1.6%) [−36.8, −1.1]; 16 ties; p = .13 |
| WHCA\* − CA\*, no risk, time per call | −12.8%; 17/3; p = .0026 | −37.2%; 16/4; p = .012 |
| Windowed ECBS − WHCA\*, no risk, time per call | −34.9%; 20/0; p < .0001 | −54.2%; 20/0; p < .0001 |

The M1 estimate also cut movement delays by 19–23% and robot-ticks in non-free
cells by about 15%. The oracle cut delays by 31–32%. At `beta = 0.3`, the
oracle gave no further detectable reduction in path cost. Robots sense the
segments next to them, and a small weight only changes local choices. Treat
the oracle as an information-sensitivity check, not an upper bound. The
comparison file holds 10 contrasts × 6 metrics for each map, both maps
together and both fleet sizes (360 rows); the tests are not adjusted for
multiple comparisons.

**Capped episodes.** The three capped E6 episodes are windowed ECBS with risk
on map 1, scenario file 6, seed 20005 (oracle with 4 robots; M1 and oracle with
8). By about tick 175, all robots but one were at their goals. Then ECBS
returned no window in 214–380 calls (25-node cap), every robot held, and the
last robot made no progress for 820–829 ticks. Group stall events stayed at 0
because only one robot was stuck; the longest no-progress streak records it.
CA\*, WHCA\* and ECBS without risk completed this instance. No completed E6
episode recorded a group stall, and its longest no-progress streak was 36 ticks.

## E7: parameter sweeps

### Live one-factor sweeps

8 robots, M1 risk, the first five instances of each map (10 paired units).
The reference is the E6 default (`w = 8`, `h = 1`, ECBS weight 1.5,
`beta = 0.3`); `beta = 0` is the E6 no-risk run.

| Change | WHCA\* | Windowed ECBS |
|---|---|---|
| `h = 2` / `h = 4` | total planning −23% / −33% (10/10 lower); SOC −2.5% / −3.2% (not distinguishable) | total planning −31% / −40% (10/10); SOC −1.9% / −3.0% |
| `w = 4` | time per call −7% (10/10); SOC −1.5% (n.s.) | time per call −10%; SOC −2.0% (8/10 lower, p = .11) |
| `w = 16` | time per call +51% (10/10); SOC +1.5% (n.s.); blocked −19% | time per call −6%; SOC −2.5%; blocked −21% |
| ECBS weight 1.1 / 1.2 | — | identical decisions (SOC ties 10/10); time per call −9% (n.s.) |
| `beta = 0` | SOC +3.5% (7/10 higher, p = .34); blocked +20% | SOC +3.5%; blocked +14% |
| `beta = 1` | SOC +0.0%; blocked −13% | SOC +0.9%; blocked −22% |
| `beta = 2` | **SOC +27%** (10/10 higher, p = .002); blocked −17% | **SOC +30%** (10/10, p = .002); blocked −21% |
| `beta = 5` | 9/10 complete; inference suppressed | 7/10 complete; inference suppressed |

ECBS time per call was 6–10% lower at every level, including the weight
changes that left every decision identical. The E7 jobs ran after the E6
reference jobs, so per-call differences of this size are treated as run-order
timing variation, not as an effect of the factor. Total-planning changes from
`h` (23–40%) and the WHCA\* `w = 16` slowdown (51%) are larger and consistent.

At `beta = 5`, the completed runs cost 173% (WHCA\*) and 206% (ECBS) more than
the default on the same instances, and lasted about 660 ticks instead of
about 230. These numbers exclude the capped runs, so they understate the
effect. The four capped runs had 7 of 8 robots at their goals, no planner
failures and 5–10 group stall events: robots moved without progress, which
is the live form of the postponement explained below. The pilot's `w = 4`
cap did not recur on held-out instances. The sweeps change one factor at a
time; they do not estimate interactions, and the tests are not adjusted.

### Static replication of the historical failure

Two robots, the historical D5 instances (scenario files 1–5 on both maps),
fixed D5 segment-HMM risk, `w = 8`, `h = 4`, priority 0. Completed runs out of
10 for wait penalty `eta = 0 / 1.3`:

| Planner | `beta = 0` | `beta = 1` | `beta = 2` | `beta = 5` |
|---|---|---|---|---|
| WHCA\* | 10 / 10 | 10 / 10 | 1 / 1 | 0 / 0 |
| Windowed ECBS | 10 / 10 | 10 / 10 | 1 / 1 | 0 / 0 |
| Full-trip ECBS (`eta = 0` only) | 10 | 10 | 10 | 10 |

`beta * (rho_max - rho_min)` is 0.96 at `beta = 1` and 1.92 at `beta = 2`.
All 80 window runs inside the arrival bound completed; 76 of the 80 outside
it cycled. With `eta = 0`, 32 of the 38 cycles kept every robot still and 6
moved robots. With `eta = 1.3`, all 38 cycles moved robots back and forth.
All 126 stuck robots cycle when replayed alone with risk and reach their
goals alone without it, so the risk costs alone cause the cycles. Full-trip
ECBS paid 3% more path cost at `beta = 5` (mean SOC 180.7 against 175.3)
and always arrived.

The historical D5-C4 run (old code) also completed at `beta ≤ 1` and failed at
`beta ≥ 3`. Its "rolling ECBS" used the full-trip backend, which is why it
succeeded then. Drop 2's windowed ECBS optimizes the same finite-window cost
as WHCA\* and fails in the same way. The failure is a property of the window
objective, not a WHCA\* defect. Practical rules: keep `beta * (risk range)`
below 1 (the system default `beta = 0.3` satisfies it for any risk), give the
window a risk-aware terminal cost, or plan full trips.

## E8: suboptimality against CBS

500 instances: 2 maps × 10 held-out seeds × 5 windows × k ∈ {2, …, 6}. Cells
give completed instances out of 100 and, in brackets, the mean SOC / CBS SOC
on instances that both CBS and the planner solved.

| k | CBS solved | Interaction | CA\* | Rolling WHCA\* | Windowed ECBS | Full-trip ECBS 1.1 / 1.2 / 1.5 |
|---:|---:|---:|---|---|---|---|
| 2 | 100 | 4 | 100 (1.012) | 95 (1.001) | 100 (1.002) | 100 / 100 / 100 (1.000) |
| 3 | 100 | 16 | 100 (1.021) | 98 (1.050) | 96 (1.001) | 100 / 100 / 100 (1.000–1.002) |
| 4 | 98 | 20 | 99 (1.023) | 93 (1.046) | 92 (1.003) | 99 / 100 / 100 (1.002–1.005) |
| 5 | 96 | 26 | 95 (1.031) | 92 (1.068) | 88 (1.005) | 96 / 99 / 100 (1.002–1.004) |
| 6 | 91 | 32 | 93 (1.040) | 82 (1.068) | 77 (1.008) | 94 / 98 / 100 (1.002–1.008) |

"Interaction" counts CBS-solved instances whose optimum exceeds the free-flow
bound. Most instances need no interaction, so mean ratios stay small. The
largest ratios were 2.50 (WHCA\*, k = 5), 1.63 (CA\*, k = 3), 1.16 (windowed
ECBS) and 1.18 (full-trip ECBS 1.5). Every full-trip ratio stayed inside its
weight. Rolling-planner failures are proven controller cycles in a
deterministic replay. Five of them occur with only two WHCA\* robots: a
head-on meeting in a one-cell corridor while the first priority alternates
every tick. CBS solved those instances. CA\* failures are prioritized plans
that found no path. Full-trip ECBS with weight 1.5 also solved the 15
instances that CBS could not solve within 5,000 nodes. Ratios are
conditional on both CBS and the planner finishing.

## Figures and runtime

Five figures, each PNG/PDF, in the held-out report directory:
`fig_m3_e6_scaling` (success, time per call and SOC against fleet size, per
map), `fig_m3_e6_soc_pairs` (paired SOC differences), `fig_m3_e7_sweeps`
(one-factor heat map), `fig_m3_e7_static` (static replication with the bound
marked) and `fig_m3_e8_suboptimality` (ratio distributions with completion
counts). All PNGs were inspected. The E6 figure was redrawn from the saved
CSVs with minimum-to-maximum bars after the run; no experiment was rerun.

| Stage | Runner seconds |
|---|---:|
| Pilot v1 | 610.4 |
| Pilot v2 | 636.1 |
| Held-out: static replay | 73.4 |
| Held-out: E8 | 106.2 |
| Held-out: E6 | 2,371.2 |
| Held-out: E7 sweeps | 1,821.7 |
| **Metered total** | **5,619.0 (93.7 minutes)** |

The held-out study used 4,372.5 of its 5,600-second cap. The metered Drop 6
total is within its 2-hour allocation. Development checks, the review and
report rebuilds are outside the budget, as in earlier drops. No held-out
result was used to change a setting.

Report-only regeneration (no experiment rerun):

```bash
uv run python -m mapf_warehouse.experiments m3 --stage report \
  --output results/paper/m3/heldout-v1
```

## Limits

- E6/E7 use one-shot instances, 10 per map and fleet size, and fleets of 4 and
  8 only. Fleets of 12–20 and all 25 scenario files stayed outside the budget.
  Drop 7 evaluates routing inside the full task stream.
- Runtimes are for this Python code on one machine. WHCA\* recomputes a BFS
  map per robot and call; this affects its ranking against ECBS.
- Risk is constant within a planning call. The arrival bound covers one robot
  with fixed risk; live risk and other robots are outside its scope.
- E7 changes one factor at a time with 10 paired units; tests are exploratory
  and unadjusted. The oracle reveals current states only.
- The group stall diagnostic needs two stalled robots; a single stuck robot
  appears in the no-progress streak, not in the stall-event count.
- E8 windows have dead ends that full maps lack, and plain CBS without symmetry
  reasoning left 15 instances without a reference.

## Git handoff

On Nov 24 the user approved the local source/config commit, the held-out run
and the results commit. Source, tests, configurations, pilots and methods are
in `2e2f82c`. This results commit adds the held-out study and the updated
documents. Nothing is merged, tagged or pushed. The system study, paper and
release remain in Drops 7–10.
