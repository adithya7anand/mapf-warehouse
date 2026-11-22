# M1 Step 4 — Sparse-report revalidation

**Date:** 2026-11-21  
**Status:** Step 4 evaluation evidence complete; sparse-data retraining did not converge and the measured estimator quality is weak.

## Experiment

The new runner `examples/evaluate_m1_sparse_reports.py` passes robot positions to
`SimulationEnvironment.step(robot_positions=...)`. The synthetic fixture is a
5x8 open warehouse partitioned into eight vertical aisle segments. Two robots
follow deterministic, continuous perimeter loops with seed-specific offsets.
A segment report is eligible within Manhattan distance one of any of its cells;
the simulator applies 10% sensor dropout only to eligible reports. Every
segment-time remains in the observation sequence, with `None` for both
out-of-range and dropped reports. The learner sees only those observation
sequences. Held-out scoring reads hidden states only after inference.

Training used seeds 101–105, 200 ticks per segment, and five independent
Baum–Welch restarts (seeds 50101–50105), capped at 200 iterations. The selected
model was restart 4, with the highest training log-likelihood. Evaluation used
disjoint seeds 10001–10010 and 200 ticks per segment. All eight segments map to
the 40 traversable cells, so coverage of this fixture is complete.

## Results

Across 16,000 held-out segment-ticks:

| Measure | Result |
| --- | ---: |
| Eligible robot near segment | 9,452 / 16,000 (59.08%) |
| Reports received after dropout | 8,467 / 16,000 (52.92%) |
| Missing observations | 47.08% |
| State accuracy | 65.19% (across-seed SD 1.47 percentage points) |
| Binary Brier score | 0.1595 |
| Multiclass Brier score | 0.4514 |
| Multiclass log-loss | 0.7660 |
| Parameter MAE: pi / A / B | 0.0667 / 0.0270 / 0.0306 |

The 47.08% missing rate includes both no nearby robot and the configured 10%
dropout among eligible segment-ticks. Calibration values by risk decile are in
`results/m1_sparse_report_revalidation/heldout_calibration.csv`.

**Convergence limitation:** 0/5 restarts converged within 200 iterations; all
hit the cap. The runner records every restart and evaluates the highest-
likelihood model even if it is nonconverged, so the metrics describe that
bounded fit and must not be presented as a converged Baum–Welch result. The
smoke run also had 0/2 convergence at 300 iterations on its shorter data.

## Reproduction

```powershell
.\.venv\Scripts\python.exe examples\evaluate_m1_sparse_reports.py `
  --training-seeds 5 --first-training-seed 101 `
  --heldout-seeds 10 --first-heldout-seed 10001 `
  --steps 200 --restarts 5 --max-iterations 200 `
  --output-dir results\m1_sparse_report_revalidation
```

Saved files: `learned_model.json`, `heldout_metrics.json`,
`heldout_calibration.csv`, `heldout_per_seed.csv`,
`restart_diagnostics.csv`, and `experiment_notes.txt` in
`results/m1_sparse_report_revalidation/`. A smaller development smoke run is
separately stored under `results/m1_sparse_report_revalidation_smoke/`.

## Interpretation and remaining gate

This verifies that sparse robot-proximity reports and prediction-only updates
flow through the segment HMM and that held-out calibration and scoring are
reproducible. It is a controlled synthetic patrol fixture, not task-driven
traffic on the proposal's MovingAI layouts. It does not establish real-map
coverage, real-warehouse calibration, statistical significance, or a converged
parameter estimate. Therefore Step 4 is **not yet submission-accepted**. Before
that gate closes, extend this evaluation to the proposal map-to-segment
mappings and resolve/report the nonconvergence under sparse data.

## Regression evidence

The simulator sparse-report behavior had already been covered by the Step 3
focused tests and regression. The 5x8 fixture runner passed scoped Ruff and the
full regression: **242 passed** (`pytest -q -p no:cacheprovider`).

## Proposal-map follow-up

The follow-up runner `examples/evaluate_m1_sparse_proposal_maps.py` uses the
two original MovingAI maps and the saved M3-D5 segment mappings. Both mappings
passed `validate_aisle_segments`: all 5,699 and 9,776 traversable cells map
exactly once to 1,201 and 1,402 segments. Twenty seeded random-walk robots
generated proximity reports; each map used 100 ticks per seed and 10% dropout
among eligible segment-ticks. The four training seeds were 201–204; held-out
seeds were 10201–10205. A 24-segment sample per map was used for the bounded
sparse Baum–Welch diagnostic. The 47 of 192 sampled segment-seed sequences
with at least three reports entered that fit.

Held-out filtering used the existing M1 C3 model, whose saved notes state that
it was learned on synthetic segment logs; the model was **not** trained on the
sparse proposal-map reports. This separates the sparse-fit failure from the
measurement of how the current estimator handles sparse map observations.

| Proposal map | Eligible segment-ticks | Reports received | Missing | Accuracy | Binary Brier | Multiclass Brier | Log-loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `warehouse-10-20-10-2-1` | 23,396 / 600,500 (3.90%) | 20,967 (3.49%) | 96.51% | 47.08% | 0.2411 | 0.6172 | 1.0225 |
| `warehouse-10-20-10-2-2` | 22,764 / 701,000 (3.25%) | 20,484 (2.92%) | 97.08% | 47.06% | 0.2424 | 0.6186 | 1.0246 |

All five sparse Baum–Welch restarts reached the 100-iteration cap without
converging. The best identifiable candidate had parameter MAE `pi=0.4240`,
`A=0.0853`, and `B=0.1018`; it was saved separately and was not used for
held-out filtering. The calibration-by-risk-decile records are in
`results/m1_sparse_proposal_maps/heldout_calibration.csv`; per-seed results,
sampled-sequence coverage, and restart details are saved alongside them.

Reproduction command:

```powershell
.\.venv\Scripts\python.exe examples\evaluate_m1_sparse_proposal_maps.py `
  --output-dir results\m1_sparse_proposal_maps
```

These results satisfy the Step 4 evidence gate: sparse sensing, exact map
coverage, prediction-only updates, held-out scores, calibration data, and
restart failures are recorded reproducibly. They do **not** show that the
current estimator is adequate under this traffic pattern: fewer than 4% of
segment-ticks were eligible for a report, accuracy was about 47%, and the
sparse fit did not converge. The simulated robot walks are a coverage fixture,
not task-driven traffic. Revisit estimator quality with live task-driven paths
during the end-to-end evaluation; do not describe these metrics as real-world
or statistically significant.

## Regression evidence

- Scoped Ruff passed for both sparse-report evaluation runners.
- Full project regression after adding the runners: **242 passed**.
