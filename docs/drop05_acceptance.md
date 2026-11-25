# Drop 5: assignment learning and policy comparisons

**Prepared:** 2026-11-24. **Branch:** `submission-drops`.
**Status:** **Drop 5 bounded core complete** on 2026-11-24: nine training runs,
330 held-out cases, 90 decision replays and seven final figures. The learned
assignment superiority hypothesis is unsupported; the negative result is retained.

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

## E4: completed final training

All nine runs completed **1,000 episodes**, giving 9,000 training episodes and
180 validation checkpoints (20 per run). Each validation checkpoint uses ten
episodes: five validation seeds under both loads. Source `fd1f18c` and its
inputs were unchanged throughout training. Baseline validation plus final
training took **3,850.4 seconds (64.2 minutes)** of the 5,400-second cap.

The [checkpoint audit](../results/paper/m2/train-v1/report/checkpoint_audit.json)
records all nine selected model hashes, successful loads and retained row
counts. Models, training histories and the
[330-case grid](../configs/experiments/m2_e5_evaluation.json) were committed in
`0975472` before held-out evaluation. No training seed was discarded.

| Learner | Selected episodes, seeds 10000 / 10001 / 10002 | Mean selected validation reward | Mean final validation reward |
|---|---|---:|---:|
| Tabular Q | 950 / 900 / 300 | −2,465.8 | −2,667.7 |
| DQN | 700 / 850 / 1000 | −2,642.2 | −2,911.2 |
| Double DQN | 900 / 700 / 350 | −2,742.3 | −3,044.3 |

The [E4 figure](../results/paper/m2/train-v1/report/fig_m2_learning_curves.png)
shows considerable early waiting by both neural learners: at episode 50,
their mean validation wait rates when assignment was possible were about
91.5%. At episode 1000 they were 0.43% for DQN and 0% for Double DQN.
Returns improved substantially, but intermediate regressions and variation
between training seeds remain visible. Validation selection improves the
retained score by construction; it does not establish stable convergence or
held-out superiority. The shaded ranges are minimum-to-maximum bands, not
confidence intervals.

## E5: completed held-out comparison

All **330 cases** finished the full 100-tick warm-up and 600-tick measurement
window. Statuses are 103 `complete` and 227 `horizon_reached`; the latter
retains unfinished tasks at the planned horizon. There were **no timeouts,
errors, unrun cases or incomplete measurement groups**. All 90 policy/metric
summary cells and 126 paired comparisons retain five task seeds. Every
learned-policy task-seed mean contains all three training repeats.

Map 1 is `warehouse-10-20-10-2-1`; Map 2 is `warehouse-10-20-10-2-2`.
The following means average training repeats within task seeds, then the
five task seeds. Full values, standard deviations, completed-task service
times and paired intervals are in the [summary CSV](../results/paper/m2/e5-v1/report/summary.csv)
and [comparison CSV](../results/paper/m2/e5-v1/report/comparisons.csv).

**Mean throughput, tasks/tick (higher is better):**

| Map, arrival rate | Nearest | Risk-aware | Tabular Q | DQN | Double DQN |
|---|---:|---:|---:|---:|---:|
| Small, .08 | 0.0813 | 0.0823 | 0.0817 | 0.0818 | 0.0823 |
| Small, .22 | 0.2097 | 0.2080 | 0.2084 | 0.2076 | 0.2069 |
| Map 1, .005 | 0.0050 | 0.0050 | 0.0050 | 0.0048 | 0.0048 |
| Map 1, .05 | 0.0170 | 0.0173 | 0.0170 | 0.0118 | 0.0137 |
| Map 2, .005 | 0.0053 | 0.0053 | 0.0053 | 0.0050 | 0.0053 |
| Map 2, .05 | 0.0160 | 0.0153 | 0.0160 | 0.0113 | 0.0143 |

**Mean measurement backlog area, task-ticks (lower is better):**

| Map, arrival rate | Nearest | Risk-aware | Tabular Q | DQN | Double DQN |
|---|---:|---:|---:|---:|---:|
| Small, .08 | 554.0 | 568.8 | 647.1 | 661.1 | 647.9 |
| Small, .22 | 2,826.0 | 2,491.6 | 2,696.5 | 2,957.9 | 3,304.5 |
| Map 1, .005 | 554.4 | 554.4 | 554.4 | 622.5 | 627.0 |
| Map 1, .05 | 7,724.6 | 7,620.0 | 7,766.5 | 8,365.9 | 8,144.8 |
| Map 2, .005 | 660.8 | 665.0 | 663.0 | 712.2 | 711.1 |
| Map 2, .05 | 8,087.0 | 8,126.2 | 8,087.0 | 8,617.5 | 8,371.5 |

**Hypothesis outcome: unsupported in this bounded study.** DQN and Double
DQN have lower mean throughput and higher mean backlog than both greedy
baselines under heavy load on all three maps. Tabular Q improves backlog over
nearest on the small heavy-load case, but does not beat risk-aware greedy
there. Transfer does not establish a general learned-policy benefit.

The proposal's key risk-aware comparison gives these DQN backlog differences:

| Heavy-load setting | DQN − risk-aware backlog area | Paired bootstrap 95% interval | Exact sign p |
|---|---:|---|---:|
| Small, .22 | +466.3 | [231.3, 701.3] | 0.0625 |
| Map 1, .05 | +745.9 | [492.3, 933.1] | 0.0625 |
| Map 2, .05 | +491.3 | [327.8, 673.9] | 0.0625 |

Intervals condition on the three trained models. With only five task seeds,
the smallest possible two-sided exact sign-test p-value is .0625; none of the
126 comparisons reaches .05. Bootstrap intervals excluding zero must not be
relabelled as a general superiority/significance result. Tests are exploratory
and unadjusted; these data do not establish how another training budget,
fleet, congestion regime or architecture would perform.

Completed-only latency can rank policies differently. On Map 1 at λ=.05,
DQN's mean service time is 269.5 ticks, below nearest's 282.8 and risk-aware's
281.1, despite its lower throughput and larger backlog. That conditional
latency does not establish better service overall. No case has an undefined
service-time mean in this study, but unfinished tasks remain excluded from it.

### Decision diagnostics

All **90 small-map replays** completed and exactly reproduced their primary
episode's total reward, completions and final backlog. Each row below averages
15 episode rates (three training seeds × five task seeds), including warm-up.

| Learner | Small-map load | Wait when assignable | Agreement with nearest | Any-action table coverage |
|---|---:|---:|---:|---:|
| Tabular Q | 0.08 | 0.00% | 65.3% | 98.6% |
| Tabular Q | 0.22 | 0.75% | 93.7% | 87.4% |
| DQN | 0.08 | 0.00% | 59.5% | — |
| DQN | 0.22 | 0.77% | 84.7% | — |
| Double DQN | 0.08 | 4.79% | 57.9% | — |
| Double DQN | 0.22 | 9.19% | 76.9% | — |

DQN differs from the nearest action on about 40.5% of assignable light-load
contexts and 15.3% of heavy-load contexts. Double DQN waits more often at
heavy load and also has larger backlog; this association does not isolate the
causal effect of waiting from its other decisions. Validation improvements
therefore did not translate into a robust operational advantage.

Agreement is measured on the learned policy's own context, not by replaying
the nearest action's consequences. Table coverage means at least one valid
action has a learned entry, not that every action is covered. These diagnostics
are on the small map only: no proposal-map fallback frequency is claimed.

## Evidence checks, figures and runtime

The [evidence audit](../results/paper/m2/e5-v1/report/evidence_audit.json) checks:

- unchanged source/input/model hashes and six neural checkpoints with finite weights;
- identical arrivals and hidden-congestion trajectories across eleven policies
  in each of 30 map/load/task-seed groups; sensor observations may differ with paths;
- 700 ticks and 600 measured ticks per case, independently recomputed completion,
  throughput, backlog-area and unfinished-task counts, and no oracle inputs;
- zero committed vertex/edge-swap collisions across all ticks, zero failed
  planning ticks during measurement and zero recorded operational stall events
  under the frozen detector; this is not a general deadlock guarantee;
- all 90 decision replays matching their primary outcomes.

There are **seven final figures**, each in PNG/PDF: the E4 learning curve and
six E5 comparisons (three metrics against both reference baselines). All PNGs
were visually inspected. An [archive regeneration check](../results/paper/m2/e5-v1/report/archive_regeneration.json)
recreated 15 CSV/JSON/PNG artifacts byte-for-byte from manifests and CSVs with
no case logs, training or simulation. PDFs also regenerated; timestamp
metadata is excluded from byte comparison. This is not a fresh-clone setup test.

| Stage | Recorded runner seconds |
|---|---:|
| Capacity pilot | 12.5 |
| Learner pilot | 2,062.1 |
| Final training, including baseline validation | 3,850.4 |
| Held-out cases | 4,405.6 |
| Decision replays | 21.5 |
| **Metered total** | **10,352.2 (172.5 minutes)** |

Final evaluation plus diagnostics used 4,427.1 of its 6,600-second cap.
Metered experiments used 2.88 of the four allocated hours. The early pilot's
baseline/setup overhead was not separately metered; 67.5 minutes remain
between the metered total and the allocation. Short correctness checks and
report generation are outside the experiment budget. No held-out result was
used to retune models, select seeds or extend the experiment.

Report-only regeneration (no experiment rerun):

```bash
uv run python -m mapf_warehouse.experiments m2 --stage report \
  --training-output results/paper/m2/train-v1 \
  --evaluation-output results/paper/m2/e5-v1
```

The [methods](m2_experiments.md) give training/evaluation commands. Existing
run directories are immutable evidence; use a fresh destination for a new run.

## Limits and Git handoff

Three training seeds and five task seeds provide limited inference. Bootstrap
intervals condition on these trained models; sign tests are exploratory and
unadjusted. A three-seed minimum-to-maximum band is not a confidence interval.
Fleet size is fixed at four, with one congestion/sensing configuration and
two loads per map. Wider fleet/congestion sweeps and proposal-map fine-tuning
remain outside the frozen core. Finite capacity pilots and 700-tick episodes
do not establish steady-state throughput or long-run queue stability. Transfer and table
coverage require careful interpretation because the small training map has
different distances from the proposal maps.

Per-case logs remain local; committed aggregate tables, manifests and selected
checkpoints support report regeneration. Resume requires the local case logs,
while a fresh clone can reproduce the experiment in a fresh directory.

The user requested a prompt before local commits. The
[experiment protocol](experiment_budget.md) requires committed source and
frozen configs/models before final evidence. On Nov 24 the user approved the local source/config commit, final training,
checkpoint/evaluation-config commit, held-out study and results commit.
Source is recorded in `fd1f18c`, and selected models/configuration in `0975472`.
The final evidence and this acceptance update form the closing local Drop 5
commit. Nothing is merged, tagged or pushed. The broader routing/system studies,
paper and release remain in Drops 6–10.
