# Drop 4: matched M1 estimation studies

**Date:** 2026-11-23. **Branch:** `submission-drops`.
**Status:** implementation and validation verified; held-out execution next. Local
commits and the frozen held-out study were approved by the user on Nov 23.

## Implementation and verification

The [M1 methods](m1_experiments.md) and
[study configuration](../configs/experiments/m1_study.json) define the
observation-only training and model-selection rule, seed splits, metrics,
coverage fixture, failure handling and reproduction commands.

- E1 compares known-parameter HMM, learned HMM, last observation and stationary
  estimators on identical logs: five noise levels × four missing rates × five
  evaluation seeds. Accuracy, log loss, Brier score, top-label/risk calibration
  and seed-level uncertainty are retained.
- E2 retains five bounded EM restarts per setting, likelihood trajectories,
  convergence and state-ordering diagnostics. Log lengths 50/200 and pooled
  segment counts 2/8/24 per training seed test parameter recovery. Training
  pools three seeds; restart scatter is not uncertainty over training datasets.
- E3 crosses two proposal maps, fleets 4/8/16 and radii 0/1/2 for each of five
  seeds. Potential reports and hidden states match across sensing conditions;
  every estimator sees the same eligible reports.
- There are 55 fitting jobs and 190 scoring jobs per study, with 760 estimator
  rows when every model is available. Nine figures are exported as PNG/PDF.
- **347 tests pass**, including 21 M1 checks; whole-repository Ruff passes.
  Tests use exhaustive latent paths, hand-calculated scores/calibration,
  paired-mask checks, hidden-label isolation, model-ordering failures,
  timeout/budget retention, resume/commit gates and a complete E1–E3 smoke run.

The first observation conditions pi directly, matching the generator and
Baum–Welch sequence convention. The online filter API is unchanged. The old
Baum–Welch docstring incorrectly claimed that pi was fixed; the implementation
already learned it. This drop corrects the description, not the algorithm.

## Validation and bounded refinement

The [initial validation run](../results/paper/m1/drop04-validation/summary.json)
completed all 245 jobs in **208.0 summed runner-seconds**, with **6/55** fits
converged at the 80-iteration limit. The initial
[configuration](../configs/experiments/m1_pilot80.json) and all outcomes remain
intact. Several likelihood curves were still improving.

One bounded corrective cycle increased the cap to **300 iterations** for
every setting, holding the observations, seeds and other settings fixed.
Convergence is reported but is not a model-selection prerequisite; the model
with the largest observation-only validation likelihood among valid ordered
fits is selected. No hidden labels or held-out scores drive selection.

The [refinement](../results/paper/m1/drop04-refinement/summary.json) completed
all **245/245** jobs in **546.5 summed runner-seconds**, with no runtime errors
or timeouts. **36/55** fits converged; **54/55** permitted emission ordering.
The invalid ordering occurred in an E2 diagnostic and remains recorded.
All five E1 noise settings supplied a selected model. Selected restarts are
31004/31004/31002/31001/31000 for noise 0/.25/.5/.75/1; the .25 and 1 models
did not converge. No additional tuning is planned.

Validation accuracy at zero added noise and 75% missing reports was 57.94%
for known HMM, 57.38% for learned HMM, 55.04% for last observation and 46.35%
for stationary. At uniform emission noise and the same dropout, learned
accuracy fell to 22.28% while stationary was 46.35%. These are validation
diagnostics, not held-out conclusions. The negative result is retained.

The two runs consumed **754.6 seconds (12.6 minutes)** together, leaving ample
room in the two-hour allocation for the frozen held-out run. Visual review
corrected the restart-dot colors and added a radius legend; no scoring or
selection logic changed. The old manifests preserve the source actually used
for each validation run, even where later presentation changes differ.

## Held-out gate and limitations

The approved next run uses seeds **20000–20004**, both maps, the full declared
grid and the committed 300-iteration configuration. It must record clean
source, an exact committed config and input hashes. Validation seeds
9000–9004 do not become held-out evidence. No held-out run has started yet.

The five-seed core replaces the aspirational 30-seed E1 expansion. Bootstrap
intervals are descriptive with so few units, and all sign tests are
exploratory/unadjusted. With five non-tied pairs, even unanimous differences
give a two-sided sign-test p-value of 0.0625.

Independent patrols may overlap. They isolate report eligibility and do not
simulate collision-resolved task traffic or establish the task/route/sensing
feedback hypothesis. Learned map estimates transfer from synthetic training;
they are not presented as successful sparse-map training. At uniform emission
noise, reports contain no state information, and an emission-order flag does
not establish latent-state identifiability.

The historical C3 model and E9 system configuration remain as recorded in
Drop 3. Any later model change must be reviewed and frozen before that study.
This drop does not complete the assignment/routing/system experiments or the
submission paper.
