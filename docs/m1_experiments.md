# M1 estimation experiments: E1–E3

The `m1` command runs matched estimator comparisons, bounded Baum–Welch
learning diagnostics and sensing-coverage sweeps. It uses the Drop 3
provenance, CSV, deadline, statistical and plotting helpers. The source is in
`src/mapf_warehouse/experiments/m1_*.py`.

## Commands and evaluation gate

```bash
uv run python -m mapf_warehouse.experiments m1 --smoke

# Validation-only execution; choose a fresh output directory.
uv run python -m mapf_warehouse.experiments m1 \
  --config configs/experiments/m1_study.json \
  --output results/paper/m1/my-validation --plot

# Resume only with identical source, inputs, software and configuration.
uv run python -m mapf_warehouse.experiments m1 \
  --config configs/experiments/m1_study.json \
  --output results/paper/m1/my-validation --resume --plot

# After local commit approval and committing the reviewed code/configuration:
uv run python -m mapf_warehouse.experiments m1 \
  --config configs/experiments/m1_study.json \
  --purpose final --output results/paper/m1/heldout-reproduction --plot
```

The final command refuses dirty source/configurations and requires the exact
JSON configuration to be committed. Held-out seeds must be reserved in the
common protocol. Pilot runs use validation seeds **9000–9004**; final runs use
**20000–20004**. Training uses **10000–10002**, and restarts use **31000–31004**.
Model selection uses validation seed 9000 with a separate observation stream.
Hidden validation labels never participate in fitting or selection.

Each fit stops after `fit_timeout_seconds` (120 s), and a timed-out fit is
never selected. The slowest committed fit took 46 s on the machine that
produced the frozen results, so on a much slower machine some fits may time
out, which changes the convergence counts and possibly the selected models.

The original [80-iteration configuration](../configs/experiments/m1_pilot80.json)
is retained. The [reviewed study configuration](../configs/experiments/m1_study.json)
uses one bounded refinement to 300 iterations, with the same data, seeds and
other parameters. No additional tuning cycle is planned for this drop.

The submission run is `results/paper/m1/drop04-heldout`, launched from clean
source commit `1409f35`. The [acceptance record](drop04_acceptance.md) records
its outcome. Reproduction uses a fresh output directory to preserve that run.

## E1: four estimators on the same logs

For each seed, evaluate 8 independent segment logs of 200 ticks under five
emission-noise levels `{0, .25, .5, .75, 1}` and four missing-report probabilities
`{0, .25, .5, .75}`. Noise mixes the emission matrix toward uniform rows:
`B_noise = (1-noise) * B + noise/3`. Transition and initial probabilities stay
fixed. The five-seed core contains **100 evaluation logs**, each scored by all
four estimators. This is the budgeted core, not the originally aspirational
30-seed expansion.

| Estimator | Definition and information |
|---|---|
| `known_hmm` | Forward filter using the actual generating A, B and pi for the condition |
| `learned_hmm` | Forward filter using the selected observation-only fit for that noise level; training has 10% dropout |
| `last_observation` | Hold the posterior proportional to `pi * B[:, last_report]` until another report arrives; use pi before the first report |
| `stationary` | Fixed stationary distribution of the true transition matrix |

The last-observation and stationary baselines know their required true
parameters. They are deliberately strong references, and must not be called
learned baselines. Missing observations are encoded as `-1` and do not cause
the latest observation to be forgotten.

All four methods receive the **same observed array**. Across noise conditions,
hidden-state paths and emission uniform draws match; dropout masks use a
separate stream and are nested across missingness rates. Saved NPZ files and
per-case hashes make these relationships auditable.

At time zero the generator samples from pi. The offline filter therefore
conditions pi directly on the first observation, then predicts through A for
subsequent ticks. This matches the Baum–Welch sequence convention. The existing
online `HMMFilter.update` API predicts before every call; its behavior was not
changed by this drop. Offline results are not exact replays of historical
online first-update semantics.

Accuracy, categorical log loss (probability floor `1e-15`), multiclass Brier
score and expected calibration error are measured on all segment-ticks. ECE
uses ten equal-width confidence bins, with probabilities of one placed in the
last bin. Two calibration definitions are recorded separately:

- `ece`: maximum class probability versus correct predicted class;
- `risk_ece`: predicted non-FREE probability versus actual non-FREE state.

Reliability diagrams pool sufficient bin counts/sums within one declared
condition; they do not treat ticks as independent replicates. Means and paired
bootstrap/sign-test comparisons use the independent seed as the unit.
Comparisons against the stationary reference are exploratory and unadjusted
for multiple comparisons. Five seeds provide limited inference resolution.

## E2: learning, convergence and state ordering

Each noise-level model uses **five random restarts** on 3 training seeds ×
8 segments × 200 ticks. A separate learning grid crosses log lengths `{50, 200}`
with pooled segments per training seed `{2, 8, 24}`, again with five restarts.
That produces **55 fits** across E1 training and E2 diagnostics. The learning
grid slices common maximum-size pools, so smaller datasets are nested within
larger ones. Training observes only report strings and missing values.

The E2 length=200/segments=8 reference repeats the same five data/initialization
combinations as E1 noise=0. Thus 55 fitting jobs cover 50 distinct combinations;
job-level convergence counts include that repeated reference and must not be
described as 55 independent training experiments.

The implementation learns A, B **and pi**. This drop corrects an old docstring
that incorrectly said pi was fixed; it does not change the fitting algorithm.
The stopping tolerance is `1e-6 × training segment-ticks`; the iteration cap
is 300 and each fit has a 120-second wall limit. All restarts, likelihood
histories, convergence flags, timeouts and numerical errors remain recorded.

Model selection is fixed before held-out execution: choose the largest
observation-only validation likelihood among finite returned fits whose
emission rows permit the existing CLEAR/FREE and STUCK/BLOCKED ordering rule.
Convergence is reported but is not a selection prerequisite. The same rule is
used for every noise condition. If all models fail the rule, the learned
estimator gets `model_unavailable`; the other baselines still run. There is no
silent fallback to a historical model.

Parameter RMSE for A, B and pi is calculated **after** fitting/selection using
the simulator's known parameters. A minimum-over-permutations error is also
recorded as a diagnostic. Neither error enters model selection. An
`emission_order_valid` flag means the naming heuristic can be applied, not that
the latent model is statistically identifiable. At noise=1 reports contain no
state information, so successful optimization need not recover the true model.

Plots retain individual restart errors and likelihood trajectories. Restart
variation is not labeled as variation across independent training datasets.

## E3: sensing coverage on both proposal maps

For each of five seeds, cross fleets `{4, 8, 16}` with report radii `{0, 1, 2}`
on both proposal maps, with 200 ticks and 10% dropout among eligible reports.
This produces **90 map conditions**, each scored by the same four estimators.
The learned model transfers from E1's zero-added-noise synthetic training; it
is not fitted on the sparse map evaluation logs.

Robots follow independent seeded, non-backtracking random patrols. Starts are
sampled without replacement, and each robot has its own movement stream, so
larger fleets preserve smaller-fleet trajectories. Radius is Manhattan distance
to any cell of a mapped segment. Eligibility masks are nested across fleet and
radius. Potential reports and hidden states are shared for the same map/seed,
even when a segment is not observable in one condition.

This is a **sensing fixture**: patrols may overlap and are not task-assigned,
collision-resolved warehouse execution. It isolates coverage effects without
the route/observation feedback loop. The full task-driven study remains Drop 7.
The sampler follows the specified HMM/proximity distributions with independent
NumPy streams; it does not reproduce the old generator's random-number order.

`eligibility_rate` divides eligible segment-ticks by all mapped segment-ticks.
`report_rate_when_eligible` divides present reports by eligible segment-ticks.
Accuracy and losses include unobserved segments. These denominators must remain
distinct when discussing sparse sensing and the historical roughly 47% accuracy.

## Files, failure handling and reproduction

Each run retains `config.json`, source/input/software provenance in
`manifest.json`, per-case immutable attempt JSONs, raw potential logs and
eligibility masks, all fits, selected models, score/calibration tables and
seed-level comparisons. The directory also contains:

- `fits.csv`, `learning_groups.csv`, `selected_models.json`, and loadable
  `selected_noise_<level>.json` files;
- `scores.csv`, `means.csv`, `calibration.csv`, `paired_comparisons.csv` and
  `summary.json`;
- nine scientific figures in PNG and PDF when `--plot` is enabled.

The study has a two-hour summed runner budget. Each fitting or scoring case
has a 120-second deadline; cases not reached remain `not_run_budget`. Completed
timeouts are not silently retried. Resume retains interrupted attempts and
charges an unknown interrupted runtime conservatively as one case allowance.
The same macOS/Linux main-thread deadline limitation as the shared harness
applies. A changed source/input/config requires a new output directory.

To regenerate tables and figures from an existing run without retraining:

```bash
uv run python -c 'from pathlib import Path; from mapf_warehouse.experiments.m1_report import summarize_m1; summarize_m1(Path("results/paper/m1/drop04-refinement"), plots=True)'
```

Replace the directory with `results/paper/m1/drop04-heldout` to regenerate the
submission figures. Training and evaluation do not rerun in this command.

The tests include exhaustive three-tick latent-path references, hand-calculated
metrics, calibration edge bins, missingness/fleet/radius nesting, label
permutations, training-label isolation, timeouts, resume, commit gates and a
complete E1–E3 smoke run under 30 seconds.
