# Drop 4: matched M1 estimation studies

**Date:** 2026-11-23. **Branch:** `submission-drops`.
**Status:** complete for the declared five-seed core. Local commits and the
frozen held-out study were approved by the user on Nov 23.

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
  Five fits repeat the shared E1/E2 reference: job-level convergence counts
  are not counts over 55 independent training datasets.
- **347 tests pass**, including 21 M1 checks; whole-repository Ruff passes.
  Tests use exhaustive latent paths, hand-calculated scores/calibration,
  paired-mask checks, hidden-label isolation, model-ordering failures,
  timeout/budget retention, resume/commit gates and a complete E1–E3 smoke run.
- All five selected-model exports load through the existing integration API
  and match the hashes in the selection record.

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

## Held-out results

The [held-out study](../results/paper/m1/drop04-heldout/summary.json) completed
**245/245 jobs**, including 55 fits, 100 E1 scoring logs and 90 E3 map
conditions, in **561.5 summed runner-seconds**. All **760 estimator rows** are
complete. There are no timeouts, runtime errors, unavailable selected models
or omitted seeds. All 55 training outcomes and the selected models exactly
reproduce the refinement, apart from measured runtime. Convergence remains
**36/55**, with **54/55** orderable models; execution success does not mean EM
convergence or correct recovery.

Seeds **20000–20004**, both maps and the full declared grid ran from the
committed 300-iteration configuration. The manifest records clean source;
source/input hashes were checked again after execution. Validation seeds
9000–9004 remain separate. Across validation, refinement and final execution,
the study consumed **1,316.1 runner-seconds (21.9 minutes)** of its two-hour
allocation.

At **zero added noise and 75% missing reports**, the five-seed means are:

| Estimator | Accuracy | Log loss | Multiclass Brier | Top-label ECE |
|---|---:|---:|---:|---:|
| Known-parameter HMM | 58.41% | 0.8772 | 0.5236 | 0.0294 |
| Learned HMM | 58.19% | 0.8856 | 0.5277 | 0.0326 |
| Last observation | 55.33% | 1.1615 | 0.6426 | 0.1991 |
| Stationary | 46.21% | 1.0419 | 0.6306 | 0.0138 |

Accuracy is higher-is-better; the other metrics are lower-is-better. The
stationary estimator's low ECE does not imply accurate discrimination.
The learned-minus-stationary accuracy difference is **11.98 percentage
points**, with a seed bootstrap interval **[11.23, 13.23]** and two-sided
sign-test **p=0.0625**. With only five independent units, this is descriptive
evidence rather than a conventional 5% significance claim. All grid means
and paired comparisons are in [means.csv](../results/paper/m1/drop04-heldout/means.csv)
and [paired_comparisons.csv](../results/paper/m1/drop04-heldout/paired_comparisons.csv).

Filtering does not uniformly improve as noise/missingness rises. At no added
noise and no missing reports, learned accuracy is 78.25%, essentially the
same as the last-observation 78.33%, although learned log loss is lower
(0.5492 versus 0.6775). At uniform emission noise and 75% missingness, learned
accuracy falls to **22.16%**, below stationary's **46.21%**. At intermediate
noise .5 the learned model also performs poorly despite converging. Thus the
blanket hypothesis of an increasing learned-filter advantage is **not
supported**; distinguish robustness of known-parameter filtering from
parameter recovery using unlabelled reports.

E3's five-seed map means illustrate the coverage effect:

| Map | Fleet / radius | Eligible segment-ticks | Learned accuracy | Stationary accuracy |
|---|---|---:|---:|---:|
| Warehouse 1 | 4 / 0 | 0.327% | 45.73% | 45.61% |
| Warehouse 1 | 4 / 1 | 0.982% | 45.97% | 45.61% |
| Warehouse 1 | 16 / 2 | 6.367% | 47.87% | 45.61% |
| Warehouse 2 | 4 / 0 | 0.281% | 45.77% | 45.65% |
| Warehouse 2 | 4 / 1 | 0.755% | 45.92% | 45.65% |
| Warehouse 2 | 16 / 2 | 4.221% | 47.12% | 45.65% |

About 90% of eligible reports arrive, as prescribed by the 10% dropout.
Eligibility increases with fleet/radius by construction, and learned/known
HMM accuracy improves modestly in this controlled fixture. Very sparse
coverage leaves all-segment accuracy close to stationary. This result does
not establish how task-driven routing would change sensing or performance.

## Scope limits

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

## E2 interpretation

For the selected zero-noise model, EM converged after 144 iterations, with
transition/emission/initial RMSE of **0.0194 / 0.0231 / 0.0865**. In contrast,
the selected noise=.5 model converged after 106 iterations but had respective
errors **0.2598 / 0.1634 / 0.3280**. The best-permutation mean error was still
0.1973, so the poor recovery is not explained entirely by the chosen labels.
These diagnostics use truth only after fitting and selection.

Across E2's ordered fits, mean transition RMSE at length 200 was 0.1854 with
2 segments per training seed, 0.0270 with 8 and 0.0180 with 24. The last mean
uses 4/5 ordered fits; the fifth ordering failure is retained. At length 50,
the corresponding errors were 0.1440, 0.2202 and 0.1223. More data did not
uniformly improve every restart or setting. Initial-probability estimation is
also limited by the number of independent sequences, not just their length.

The study supports reporting sensitivity to data size and initialization. It
does not establish guaranteed parameter recovery, reliable identification
under high noise, or convergence of every restart.

## Artifacts and reproduction

All figures have matching PDF exports alongside their PNGs.

| Evidence | Artifact |
|---|---|
| Frozen source, configuration, seeds and case outcomes | [Manifest](../results/paper/m1/drop04-heldout/manifest.json) |
| Four estimator metrics and all per-seed outcomes | [Scores](../results/paper/m1/drop04-heldout/scores.csv), [accuracy figure](../results/paper/m1/drop04-heldout/figures/e1_accuracy.png) |
| Top-label and non-FREE calibration | [Calibration bins](../results/paper/m1/drop04-heldout/calibration.csv), [reliability figure](../results/paper/m1/drop04-heldout/figures/e1_reliability.png) |
| All restarts, convergence and parameter errors | [Fits](../results/paper/m1/drop04-heldout/fits.csv), [parameter recovery](../results/paper/m1/drop04-heldout/figures/e2_parameter_recovery.png), [likelihood curves](../results/paper/m1/drop04-heldout/figures/e2_likelihood_curves.png) |
| Map sensing sensitivity | [Coverage](../results/paper/m1/drop04-heldout/figures/e3_coverage.png), [accuracy versus coverage](../results/paper/m1/drop04-heldout/figures/e3_coverage_accuracy.png) |
| Selected zero-noise model used for E3 transfer | [Loadable model](../results/paper/m1/drop04-heldout/selected_noise_0.0.json) |

Regenerate figures/tables without training or evaluating again:

```bash
uv run python -c 'from pathlib import Path; from mapf_warehouse.experiments.m1_report import summarize_m1; summarize_m1(Path("results/paper/m1/drop04-heldout"), plots=True)'
```

The [methods guide](m1_experiments.md) gives the full fresh-directory command,
including the committed configuration and `--purpose final`. Final-paper
selection and page layout remain in Drops 8–9; these are the retained source
figures, not a completed paper.

## Git checkpoints

Local commits were explicitly approved before staging. The checkpoints are:

| Drop | Local commit | Scope |
|---|---|---|
| 1 | `9d17b56` | Scope, proposal evidence checklist and paper outline |
| 2 | `5f03c62` | Routing corrections, finite-window ECBS and execution diagnostics |
| 3 | `bb4e073` | Shared harness, seed protocol and validation evidence |
| 4 | `1409f35` | M1 implementation, validated configuration and both validation runs |

The held-out manifest records `1409f35` with both `git_dirty=false` and
`source_dirty=false` at launch. Subsequent reporting edits do not change the
runner, model-selection rule, configuration or experiment input bytes.
The completed results and analysis are saved in a follow-up Drop 4 commit.
Nothing is merged, tagged or pushed; the earlier milestone tags are preserved.
