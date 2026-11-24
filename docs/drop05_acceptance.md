# Drop 5: assignment learning and policy comparisons

**Prepared:** 2026-11-24. **Branch:** `submission-drops`.
**Status:** code, validation pilot and final configuration ready; local commit
approval received on Nov 24; final training/evaluation next. Drop 5 is not yet complete.

## Implemented scope

The [methods](m2_experiments.md) and
[final configuration](../configs/experiments/m2_study.json) define the study.
Tabular Q-learning, DQN and Double DQN train in the actual shared simulator
with hidden congestion, sparse HMM reports, movement delays and rolling WHCA*.
Training is on the generated 6×6 map; evaluation includes both proposal maps.

The runners provide fixed-horizon episodes, disjoint training/validation/test
seeds, validation checkpoint selection, per-run and batch wall limits,
incremental outcomes, conservative interruption accounting and seed-level
statistics. Evaluation refuses missing training checkpoints. Reports require
all training repeats within a task seed and compare with **both** nearest and
risk-aware greedy. Undefined service-time means remain explicit.

DQN greedy calls now preserve the exploration counter and RNG, so validation
cannot alter future exploration. Optional reward scaling, Huber loss and
gradient clipping preserve the original defaults. The pilot did not select
those alternatives. Tabular checkpoints use the harness-compatible JSON schema.

## Validation evidence

- **366 tests pass**; repository-wide Ruff passes.
- Nineteen M2 tests cover normalization with known numeric references,
  finite-difference Huber gradients, clipping, unchanged greedy evaluation
  state, old/new checkpoint compatibility, seed isolation, missing checkpoints,
  complete training-repeat groups, both reference baselines, budget/timeouts,
  interruption recovery, archive-safe reporting and the full smoke pipeline.
- The capacity pilot contains 50 episodes over ten arrival rates and five
  validation seeds. All measurement windows completed (7 `complete`, 43
  `horizon_reached`); runtime was **12.5 seconds**.
- All ten learner variants completed 300 episodes on training seed 10000,
  taking **2,062.1 summed training-run seconds**. Initial baseline-validation
  time was not separately metered; the new runner includes it in the budget.
- The [pilot learning curves](../results/paper/m2/pilot-v1/report/fig_m2_learning_curves.png)
  and [selection record](../results/paper/m2/pilot-v1/report/pilot_selection.json)
  retain instability and the rejected stabilization variants.

| Policy | Selected pilot setting | Best validation mean reward |
|---|---|---:|
| Nearest greedy | Fixed baseline | −2,970.8 |
| Risk-aware greedy | Fixed baseline | −2,663.0 |
| Tabular Q | γ=.95 | −2,299.6 |
| DQN | Original defaults | −2,607.6 |
| Double DQN | Original defaults | −2,705.3 |

Higher reward is better. These are selection scores from one training seed,
not independent evidence that learned policies beat greedy. DQN's final
300-episode checkpoint regressed to −9,226.7 despite its better earlier
checkpoint; validation selection must be distinguished from stable learning.

## Frozen final work

1. Commit reviewed source/configuration after user approval.
2. Train each selected learner on seeds 10000–10002 for 1,000 episodes,
   validate every 50, and retain every seed's selected checkpoint. The training
   batch cap is 5,400 seconds; each run has 1,800 seconds.
3. Save the nine selected models and exact E5 case list in a local commit.
4. Run **330 cases**: three maps × two loads × five task seeds × eleven
   policies (two greedy plus three learners × three training seeds).
   The evaluation cap, including decision replays, is 6,600 seconds.
5. Inspect all results/figures, record supported or unsupported hypotheses,
   and commit the completed evidence and acceptance update locally.

The held-out seeds are 20000–20004. Small-map loads are .08/.22 tasks per tick;
proposal-map loads retain .005/.05 from Drop 3. A 100-tick warm-up precedes a
600-tick measurement window. No held-out result has been used for selection.

Pilot timing projects about 68 minutes for final training. Capped training
plus evaluation, metered pilots and a roughly five-minute reserve fit the
four-hour allocation. Actual timeouts and unrun cases remain outcomes, not
reasons to silently omit seeds. Negative results can satisfy the experiment
requirement; superiority is not a completion gate.

## Limits and Git handoff

Three training seeds and five task seeds provide limited inference. Bootstrap
intervals condition on these trained models; sign tests are exploratory and
unadjusted. A three-seed minimum-to-maximum band is not a confidence interval.
Finite capacity pilots do not establish queue stability. Transfer and table
coverage require careful interpretation because the small training map has
different distances from the proposal maps.

Per-case logs remain local; committed aggregate tables, manifests and selected
checkpoints support report regeneration. Resume requires the local case logs,
while a fresh clone can reproduce the experiment in a fresh directory.

The user requested a prompt before local commits. The
[experiment protocol](experiment_budget.md) requires committed source and
frozen configs/models before final evidence. On Nov 24 the user approved the local source/config commit, final training,
checkpoint/evaluation-config commit, held-out study and results commit.
Nothing is merged, tagged or pushed.
