# End-to-end system comparison — submission-readiness Step 7

**Run date:** 2026-11-21  
**Status:** bounded proposal-map comparison complete; one oracle episode was
censored at the 500-tick cap.

## Reproduction

Runner: `examples/run_submission_step7_end_to_end.py`  
Artifacts: `results/end_to_end_step7/`

```powershell
uv run --offline --no-sync python examples/run_submission_step7_end_to_end.py
```

The runner evaluates both proposal MovingAI maps, seeds 7300 and 7301, four
robots, λ=0.3 arrivals over 10 ticks, k=3 candidate robots, 10% missing
probability for eligible reports, movement delay probability 0.2, and rolling
WHCA* with window 8. The assignment policy is `RiskAwareGreedy(5.0)`; the
planner risk weight is 0.3 with wait penalty 1.3. The actual D5 segment mapping
and learned M1-C3 parameters are loaded for every run.

The three matched conditions are no risk, live HMM risk, and oracle planner
risk. The oracle callback reads the hidden state only when M3 scores a route;
the assignment policy continues to receive estimated HMM risk. The simulator
advances the same seeded hidden process and applies hidden blockage/delay in
all conditions. Task arrival streams match across conditions for each map and
seed.

## Results

| Map | Condition | Mean completed tasks | Mean episode ticks | Mean throughput / tick | Mean service time* | Mean assignment delay | Planner failures | Cap hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| warehouse-…-2-1 | No risk | 3.0 | 251.5 | 0.01159 | 168.88 | 0.125 | 0 | 0/2 |
| warehouse-…-2-1 | HMM risk | 3.0 | 237.0 | 0.01231 | 165.00 | 0.125 | 0 | 0/2 |
| warehouse-…-2-1 | Oracle planner | 2.5 | 351.5 | 0.00793 | 150.83 | 0.125 | 0 | 1/2 |
| warehouse-…-2-2 | No risk | 3.0 | 312.5 | 0.00956 | 229.00 | 0.125 | 0 | 0/2 |
| warehouse-…-2-2 | HMM risk | 3.0 | 267.0 | 0.01130 | 198.63 | 0.125 | 0 | 0/2 |
| warehouse-…-2-2 | Oracle planner | 3.0 | 265.0 | 0.01122 | 195.75 | 0.125 | 0 | 0/2 |

The suffixes identify the full map names `warehouse-10-20-10-2-1` and
`warehouse-10-20-10-2-2`. One map-1 oracle run completed three of four tasks
before its cap; that one remaining task is censored. The other 11 missions
drained. Across all 12 runs, 35 of 36 generated tasks completed. Every task was
assigned at most once; there were zero failed planning windows and zero robot
position-invariant violations. The execution resolver prevented any attempted
movement conflicts before committing positions.

Sensor eligibility remained sparse: only 0.63–0.83% of segment-ticks were
eligible for a proximity report, depending on map and condition. Among
eligible segment-ticks, 90.0–90.6% produced an observation, consistent with
the configured 10% missing probability. This separates report sparsity from
missingness among eligible reports.

The HMM-risk condition had lower mean mission ticks and service time than
no-risk on both maps in this two-seed sample. Oracle planner risk was similar
to HMM risk on map 2 and hit the cap once on map 1. These are descriptive
results only: two seeds, a short arrival horizon, and one censored mission do
not establish that estimated risk generally beats no-risk or oracle routing.

`per_episode.csv` contains reward, arrivals, assignment delay, service time,
throughput, planning time, movement delays, blocked attempts, conflict
attempts, report coverage, wall time, and cap flags. `summary.csv` includes
means and population standard deviations across the two seeds.

## Acceptance notes

- Live M1 filtering uses the learned C3 model and the proposal-map segment
  mapping while robots move. It does not use the synthetic dense-sensor mode.
- M2 assigns FIFO tasks with the M1 risk-aware greedy policy. The DQN
  checkpoints were not used because Step 6 showed worse service and assignment
  delay in this setup; their separate results remain reported there.
- M3 replans with rolling WHCA* and current risk each tick. Hidden states stay
  in simulation/execution and the oracle-only planner callback.
- One oracle mission was censored, and its service-time mean includes only
  tasks completed before the cap. Treat that comparison as partial.
- The grid uses two seeds and λ=0.3; it is an integration acceptance sample,
  not a broad throughput or significance study.

## Verification

The runner passed scoped Ruff. The project regression after the Step 6 source
changes passed **245 tests**; no source code changed during this Step 7 run.
