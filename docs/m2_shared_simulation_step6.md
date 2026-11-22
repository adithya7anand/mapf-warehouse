# M2 shared-simulator re-evaluation — submission-readiness Step 6

**Run date:** 2026-11-21  
**Status:** bounded evaluation completed; DQN superiority is not supported.

This follow-up extends the earlier M2-D6/D7 warm-start RiskMap comparison. It
uses the shared simulator during task assignment and route execution, rather
than a static post-warmup risk snapshot. Results are descriptive over two
matched evaluation seeds, not statistical evidence.

## Scope and reproduction

Runner: `examples/run_m2_step6_shared_simulation.py`  
Artifacts: `results/assignment_experiments/m2_step6_shared_simulation/`

```powershell
uv run --offline --no-sync python examples/run_m2_step6_shared_simulation.py
```

The run covers the generated 6×6 map with four center obstacles, seven
profiles, three risk conditions, five policies, and seeds 6200 and 6201 (210
evaluation episodes). Each profile uses 20 arrival ticks. The baseline is
λ=0.5, 4 robots, k=2 candidates, delay probability 0.2, and 10% missing
eligible reports. Five one-factor profiles change arrival rate (λ=0.8), fleet
size (2), candidate count (4), delay probability (0.4), or missingness (30%).
The combined-stress profile uses λ=0.8, k=4, delay probability 0.4, and 30%
missing reports. Routing uses rolling WHCA* with a five-tick window and risk
weight 0.3. Tabular Q was trained for 25 episodes per profile in the shared
environment. DQN and Double-DQN use the D4 seed-101 checkpoints; they were not
fine-tuned for this experiment.

All three conditions retain the same hidden congestion process, proximity
sensing, task stream, and movement delay/block behavior for a matched seed.
`no_risk` supplies zero risk to assignment and planning costs; `hmm_risk` uses
the live M1 RiskMap for both; `oracle_planner` keeps the HMM estimate in policy
features and gives true hidden state only to the planner cost callback. Oracle
state is never read by a policy or stored in policy transitions.

## Results

Across 210 runs, 2,607 of 2,610 generated tasks completed. Three tasks remained
in three matched-policy rows from the same `delay_high`/oracle-planner/seed-6200
scenario at the 250-step cap. These are censored, not completed comparisons.
There were no robot-position invariant violations. The planner recorded 92
failed ticks in total (88 no-risk, 4 HMM-risk, 0 oracle-planner); runs with
failures continued. The execution resolver recorded conflict attempts, which
it prevented before movement; counts and cap flags are in `per_episode.csv`.

Mean nearest-greedy results under HMM risk, varying one factor at a time:

| Profile | Mean completed | Mean throughput / tick | Mean service time | Mean assignment delay | Cap hits |
|---|---:|---:|---:|---:|---:|
| baseline | 11 | 0.1873 | 21.37 | 6.38 | 0/2 |
| load_high | 16 | 0.2405 | 27.56 | 13.81 | 0/2 |
| fleet_small | 11 | 0.1470 | 34.94 | 22.40 | 0/2 |
| candidates_high | 11 | 0.1873 | 21.37 | 6.38 | 0/2 |
| delay_high | 11 | 0.1909 | 22.73 | 6.88 | 0/2 |
| missing_high | 11 | 0.2018 | 19.30 | 6.30 | 0/2 |
| combined_stress | 16 | 0.2081 | 31.50 | 15.88 | 0/2 |

Mean results under HMM risk:

| Profile | Policy | Mean tasks completed | Mean throughput / tick | Mean service time | Mean assignment delay | Mean reward |
|---|---|---:|---:|---:|---:|---:|
| baseline | nearest greedy | 11 | 0.1873 | 21.37 | 6.38 | −256.0 |
| baseline | risk-aware greedy | 11 | 0.1810 | 21.99 | 7.06 | −261.0 |
| baseline | tabular Q | 11 | 0.1873 | 21.37 | 6.38 | −256.0 |
| baseline | DQN | 11 | 0.1650 | 27.49 | 14.74 | −342.5 |
| baseline | Double-DQN | 11 | 0.1596 | 28.80 | 14.95 | −362.0 |
| combined_stress | nearest greedy | 16 | 0.2081 | 31.50 | 15.88 | −504.0 |
| combined_stress | risk-aware greedy | 16 | 0.2081 | 31.50 | 15.88 | −504.0 |
| combined_stress | tabular Q | 16 | 0.2081 | 31.50 | 15.88 | −504.0 |
| combined_stress | DQN | 16 | 0.1435 | 46.53 | 30.59 | −744.5 |
| combined_stress | Double-DQN | 16 | 0.1513 | 45.06 | 29.94 | −721.0 |

Nearest-greedy condition sensitivity:

| Profile | Condition | Mean service time | Mean assignment delay | Mean throughput / tick |
|---|---|---:|---:|---:|
| baseline | no risk | 21.98 | 7.62 | 0.2018 |
| baseline | HMM risk | 21.37 | 6.38 | 0.1873 |
| baseline | oracle planner | 20.54 | 6.98 | 0.2018 |
| combined_stress | no risk | 41.00 | 21.47 | 0.1780 |
| combined_stress | HMM risk | 31.50 | 15.88 | 0.2081 |
| combined_stress | oracle planner | 38.56 | 20.47 | 0.1920 |

Estimated-risk and oracle conditions do not have a stable ordering across
profiles. Candidate count did not change nearest-greedy in this map because
nearest selection already lies within either candidate set. Risk-aware greedy
was close to nearest-greedy and usually did not improve service. Both DQN
variants completed all tasks in the uncensored baseline and combined-stress
episodes, but had longer service and assignment delays. The proposal's
learned-policy superiority hypothesis remains unsupported.

Tabular-Q training rewards were mixed: the last-five-episode average improved
over the first five for baseline (−244.2 to −175.0), fleet_small (−444.8 to
−386.2), delay_high (−223.8 to −205.4), and missing_high (−238.6 to −181.6),
but worsened for load_high (−525.8 to −607.0) and combined_stress (−634.6 to
−726.6). This is not stable convergence evidence. Per-episode training rewards
and evaluation metrics are retained in the CSV artifacts.

## Integration fix prompted by the first diagnostic

The initial diagnostic was excluded: duplicate task endpoints caused the
rolling planner to reject repeated robot goals, producing 217 failed planning
ticks in one representative episode and frequent caps. The assignment
environment now prioritizes active task goals and assigns a temporary yield
waypoint when another robot has the same goal or occupies a busy robot's
target. A regression test covers shared pickup endpoints and verifies task
completion. The current grid still records 92 failed planning ticks, mostly in
no-risk DQN runs, and three censored episodes under oracle planning with high
movement delay.

The environment also records planner time per step. The cached global mean
risk is updated from the full RiskMap snapshot only when the policy risk
callback uses that RiskMap; an explicit zero-risk override does not leak the
simulation's posterior into policy features. The focused assignment suite
passed (44 tests), the full suite passed (**245 tests**), and scoped Ruff
passed on the runner, environment, and assignment tests.

## Limits

- This is a generated 6×6 map, not either proposal map; proposal-map shared
  execution belongs to the next end-to-end step.
- Only two matched seeds were evaluated. Reported means are descriptive.
- DQN checkpoints were trained in the earlier independent-motion D4 setup.
- Three matched-policy episodes from one high-delay/oracle scenario were
  censored at 250 ticks; do not treat them as completed comparisons.
- Execution-conflict counters measure attempted conflicts resolved before
  movement; the simulator's final-position invariant remained satisfied.
- The 92 planner failures and HMM/oracle ordering are sample outcomes, not
  general conclusions about the estimator or planner.
