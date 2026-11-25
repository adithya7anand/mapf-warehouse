# Submission scope and experiment budget

**Prepared:** 2026-11-21; **updated:** 2026-11-25. **Execution:** Drop 3 pilot complete;
Drop 4 M1, Drop 5 M2 and Drop 6 M3 cores complete; the held-out system
evaluation has not started.
These are proposed local compute limits, not measurements of required runtime.
The timing pilot in Drop 3 will select the final configurations before held-out
evaluation. The drop numbering follows [the completion plan](completion_plan.md).

The [Drop 3 acceptance record](drop03_acceptance.md) reports 244.0 summed
runner-seconds across 24 batch cases, plus about seven seconds for an isolated
historical-adapter check. The [v1 protocol](../configs/experiments/protocol.json)
and [system grid](../configs/experiments/e9_system.json) reserve disjoint seeds
and use 100 warm-up + 600 measurement steps. Mean-runtime projection is 38.8
minutes for 120 cases; twice pilot P95 projects 99.8 minutes. These estimates
apply to the sampled WHCA*/HMM conditions; the two-hour batch cap remains enforced.

Drop 4 retains an initial 245-job validation run (208.0 summed runner-seconds)
and one refinement from 80 to 300 EM iterations with unchanged data/seeds.
The [M1 configuration](../configs/experiments/m1_study.json) uses 120-second
fit/scoring limits, five evaluation seeds, both maps and five EM restarts.
Validation, refinement and held-out execution all count toward its two-hour
allocation. The refinement consumed 546.5 seconds and held-out execution
561.5 seconds, for **1,316.1 seconds (21.9 minutes)** across the three runs.
All 245 final jobs completed. See the [acceptance record](drop04_acceptance.md)
for outcomes and retained failures of convergence/parameter recovery.

Drop 5 completed a 12.5-second capacity pilot, 2,062.1 seconds of learner
pilot runs, 3,850.4 seconds of final training (including baseline validation),
and 4,427.1 seconds of E5 evaluation/diagnostics. All nine 1,000-episode training
runs, 330 held-out cases and 90 decision replays completed. The metered total
is **10,352.2 seconds (172.5 minutes)** of the four-hour allocation. The early
pilot baseline/setup cost was not separately metered; the difference between
the metered total and the allocation is 67.5 minutes. The
[M2 configuration](../configs/experiments/m2_study.json) retains its 5,400-second
training cap and the evaluation cap remains 6,600 seconds. See the
[acceptance record](drop05_acceptance.md) for results, audit and scope limits.
The user approved local source/model/config/results commits and the study on Nov 24.

Drop 6 ran two validation pilots: 610.4 runner-seconds (68 jobs) and
636.1 runner-seconds (76 jobs, final code). The held-out study used 4,372.5
of its 5,600-second cap ([M3 configuration](../configs/experiments/m3_study.json)).
The metered Drop 6 total is **5,619.0 seconds (93.7 minutes)** of its two-hour
allocation. All 550 held-out jobs ran; 7 live episodes reached the step cap.
See the [acceptance record](drop06_acceptance.md).

Drop 7's [E9 implementation](system_experiments.md) retains the 120 primary
cases and adds 36 focused heavy-load cases. Validation uses 12 primary and 18
secondary cases on seed 9000, capped at 900 and 650 runner-seconds respectively.
Final caps are conservatively reserved at 6,300 and 1,150 seconds, keeping
pilot plus final allowances inside the 2-hour and 0.5-hour allocations.
Observed pilot times and projections are in [Drop 7 acceptance](drop07_acceptance.md).
Final source/config commit approval and held-out execution remain pending.

## Scope decisions

- Use the existing synthetic congestion simulator, both proposal maps, and a
  small generated map for RL training. Real sensor data and field validation
  are outside this submission.
- Keep HMM/Baum-Welch, tabular Q/DQN/Double DQN, and CA*/WHCA*/CBS/ECBS as the
  algorithm families. Coupled HMMs and additional learning algorithms are
  excluded, including from the release buffer.
- Investigate routing correctness before freezing new measurements. Document
  the implemented ECBS variant; a runtime cap or heuristic fallback is not a
  proof of infeasibility or a window-level suboptimality guarantee.
- Give each module one bounded corrective cycle after the pilot. Keep failed
  training runs and negative results. Superiority, convergence, and statistical
  significance are not completion gates.
- Preserve the existing accepted results as baseline evidence. Write new final
  measurements to `results/paper/<experiment>/<run-id>/` after Drop 3 adds the
  tracking exception. Do not overwrite or pool incompatible historical runs.

## Budget and priority

The initial ceiling is **12 summed runner-hours** on the local machine, including
pilots, training, evaluation, and corrective reruns. Parallel runs consume the
sum of their elapsed hours; parallelism does not increase the budget. This is a
planning default, not a claim that all aspirational sweeps will fit. Development,
paper writing, and short correctness tests are outside this experiment budget.

| Work | Budget | Required core | Optional within the same cap |
|---|---:|---|---|
| Drop 3: timing and measurement pilot | 1 h | Tiny runs covering each runner, both maps where relevant, timeout/resume checks, and cost estimates | Additional timing repeats |
| Drop 4: M1 (E1-E3) | 2 h | Matched learned/true-parameter/last-observation/stationary comparisons on identical logs; both sparse proposal maps; five held-out seeds per map; five bounded EM restarts | Expand toward the noise/missingness grid, log-length and sensing-coverage sweeps |
| Drop 5: M2 (E4-E5) | 4 h | Train/fine-tune tabular Q, DQN and Double DQN in shared simulation; three training seeds; at least five held-out task seeds; both greedy baselines; transfer evaluation on both maps | Five training seeds, ten task seeds, more training episodes, intermediate loads |
| Drop 6: M3 (E6-E8) | 2 h | CA*/WHCA*/windowed ECBS under live congestion; both maps; representative scenarios; fleets 4 and 8; zero/nonzero risk; small CBS references | Larger fleets, more scenarios, wider parameter sweeps |
| Drop 7: main E9 | 2 h | Target 120 matched episodes: two maps x three risk conditions x two loads x ten seeds | Expand the same frozen design to twenty seeds |
| Drop 7: focused ablations | 0.5 h | Selected assignment-only/planning-only risk and greedy/learned-policy comparisons; inspect capped runs | More missingness/delay stress cases |
| Drop 8-9: analysis generation | 0.5 h | Tables/figures and seed-level uncertainty from frozen outputs | Additional presentation variants |

**Per-run guardrails:** pilot with a 60-second wall-clock limit for one routing
call, a 10-minute limit for an evaluation episode, and a 30-minute limit for a
single EM restart or RL training run. These are initial ceilings, not targets.
Select tighter production limits from the pilot and record them in the frozen
configuration. Record timeouts and partial training explicitly; do not silently
retry only unsuccessful seeds. Existing high-level node limits do not replace
wall-clock limits. Drop 3 enforces routing, evaluation and batch limits on
macOS/Linux; the frozen E9 config uses tighter 5-second routing and 120-second
episode limits. EM/training runners must use the same deadline/status pattern
when added in Drops 4–5.

If timing predicts that the core will exceed its allocation, remove optional
cells first, then reduce a predeclared balanced grid or the common training
budget. Keep both maps, every primary baseline, and matched seeds. If the core
still cannot fit, record the reduced sample and scope gap before launching it;
do not label an unfinished target complete. Do not use held-out performance to
decide which seeds or configurations to retain. Unfinished planned cases get
an explicit status such as `not_run_budget`, distinct from `timeout`.

## Frozen protocol requirements (Drop 3)

1. Separate training, validation/pilot, and final evaluation seeds. Assign seed
   ranges in a machine-readable configuration before final runs; none are
   frozen by this planning document. Choose hyperparameters/checkpoints on
   validation data and report variation across training seeds.
2. Record the source commit, clean/dirty state, command, all parameters, software
   versions, input/model hashes, seeds, wall limits, and hardware description.
   Commit code and configurations before final runs. Wait for the user's local
   commit approval; do not run final evidence against an unrecorded code state.
3. Separate task, hidden-congestion, sensor, movement-delay, and policy RNG
   streams. Verify that matched conditions share exogenous task/congestion
   trajectories, rather than assuming identical top-level seeds guarantee it.
   Observations may legitimately differ when policies move robots differently.
4. Save per-run outcomes incrementally with a unique run ID and resumable status.
   Include failures, missing cases, and timeouts in the final manifest.
5. Estimate offered load from pilot service capacity. Choose a sustainable light
   load and a clearly defined heavy load; allow and report backlog growth under
   overload. Do not select loads to favor one policy.
6. Use common warm-up, arrival, measurement, and optional drain horizons across
   conditions. Aim for at least 200 arrival ticks and enough tasks to exercise
   assignment. Final lengths must be chosen by the pilot; an arbitrary arrival
   horizon alone does not establish sustained-load evidence.

## Risk conditions and interpretation

| Condition | Assignment information | Planner information | Status |
|---|---|---|---|
| `no_risk` | Zero risk | Zero risk | Existing |
| `hmm_risk` | Live estimated risk | Live estimated risk | Existing |
| `oracle_planner` | Live estimated risk | Current true-state risk | Existing diagnostic; retain separately |
| `oracle_system` | Current true-state risk | Current true-state risk | Implemented and isolation-tested in the Drop 3 evaluation harness |

The primary E9 grid uses `no_risk`, `hmm_risk`, and `oracle_system`, holding
RiskAwareGreedy and the chosen WHCA* configuration fixed across conditions.
Drop 3 implements the evaluation-only oracle path and isolation checks. The
full primary experiment has not run; later drops review and commit the frozen
configuration/model before held-out evaluation.
Hidden state must never enter ordinary-policy training, replay, or HMM fitting.
Use `oracle_planner` as a separate ablation, not as an interchangeable label.

The oracle reveals the current state, not future states or optimal actions.
It need not dominate a heuristic HMM controller. Describe paired performance
differences as sensitivity to information; do not present them as a proven
upper bound or a pure causal measure of the cost of uncertainty. A fallback to
the existing planner-only oracle must be declared as a scope reduction.

## Metric and analysis rules

- Primary throughput uses a shared measurement horizon. Report arrivals,
  completions, unfinished backlog, completion fraction, and backlog area.
  A variable-length mission's completed-tasks/finish-time is a separate metric.
- Label service-time means/quantiles as conditional on completed tasks when
  episodes are censored. Always pair them with completion/backlog/cap counts.
- Measure committed vertex and edge-swap collisions separately from attempts
  prevented by execution. Do not hard-code a zero collision count.
- A configurable no-progress streak is a **stall indicator**, not proof of
  deadlock. Keep planner failure, stall, movement delay, and cap-hit counters
  separate; state the threshold and progress definition in the report.
- Separate report eligibility from sensor dropout among eligible segments.
  The random-walk M1 fixture and task-driven end-to-end experiment have different
  coverage; do not mix their denominators or assert an untested causal link.
- Compute paired differences/uncertainty at the independent seed or scenario
  level, not by treating correlated segment-ticks as independent replicates.
  Preserve matching across conditions and clustering across training seeds.
  Ten seeds is a practical target, not a significance guarantee.

## Exit gate

Each module must have a reproducible baseline comparison, recorded failures,
and an honest supported/unsupported/inconclusive conclusion. Before final
execution, Drop 3 must publish the concrete grid and predicted runtime within
this budget. Before release, Drops 8-10 must link every paper claim to a frozen
result and its generation command.
