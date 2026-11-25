# E9: integrated system experiment (Drop 7)

**Protocol prepared:** 2026-11-25. **Executed:** 2026-11-25 from committed source
`ed5b3bf` (`primary-v1`, `secondary-v1`); outcomes are in the
[acceptance record](drop07_acceptance.md). Validation pilots are not final evidence.

## Frozen comparison

The [primary grid](../configs/experiments/e9_system.json) retains the Drop 3
validation-calibrated configuration: both proposal maps, scenario 1, four robots,
100 warm-up plus 600 measurement ticks, continuous arrivals through tick 700,
no drain, arrival rates 0.005 and 0.05 tasks/tick, WHCA* window 8/commit 1,
routing risk weight 0.3 and wait penalty 1.3. Assignment is risk-aware greedy
(weight 5). There are 10 task/congestion seeds (20000–20009), paired across
`no_risk`, `hmm_risk` and `oracle_system`: **120 episodes**. The grid ordering
interleaves maps and loads within each seed. No performance setting changed
from Drop 3; the order only improves balance if the budget is exhausted.

The risk model remains the dense-trained M1 C3 model at
`results/hmm_segment_learning_m1_c3/learned_model.json`, as in Drops 3, 5 and 6.
This is not a new fit on Drop 7 observations or a claim that sparse training
recovers the hidden model. The hidden transition/emission distribution, sensor
missingness (0.1), movement delay (0.2) and input hashes are saved per batch.
The Drop 3 load pilot left 0–2 unfinished tasks at the lower rate and 24–29
at the higher rate. These finite-horizon observations motivate lower/higher
load labels; they do not establish steady-state stability. The lower load
has few completions, so service-time sample sizes must accompany its means.

The full-system oracle supplies the current true-state risk to assignment and
routing. Tick zero supplies the hidden-model prior because no state exists yet.
The oracle is evaluation-only; policies run without learning or exploration.
Ordinary HMM observations, training and replay never receive the hidden state.
`oracle_planner` supplies true-state risk only to routing and remains separate.

## Focused heavy-load comparisons

The [secondary grid](../configs/experiments/e9_secondary.json) contains **36
new episodes**: two maps, higher load only, seeds 20005 and 20006, nine cases
per map/seed. Every comparison uses the HMM/risk-aware-greedy/WHCA* reference
from this secondary batch, not an unmatched pooled primary mean.

| Variant | Change from HMM reference |
|---|---|
| `ecbs` | Windowed ECBS, weight 1.5, high-level node cap 25 |
| `nearest` | Nearest-robot greedy assignment |
| `dqn` | All three validation-selected Drop 5 DQN checkpoints; no fine-tuning |
| `hmm_assignment` | HMM risk in assignment; zero routing risk |
| `hmm_planner` | Zero assignment risk; HMM risk in routing |
| `oracle_planner` | HMM assignment; current true-state routing risk |

DQN's three training repeats are averaged within each task seed **before**
paired inference. A missing training repeat invalidates that task seed for the
metric; it is never replaced with a lucky checkpoint. These are small-map
policy transfer tests. Two task seeds make secondary intervals descriptive
and very weak evidence; the planned scope intentionally prioritizes the
10-seed primary comparison over broad secondary sweeps. A planner comparison
here concerns a continuing task stream, unlike Drop 6's one-shot missions.

## Measurements and inference

`episodes.csv` retains every planned case including timeouts and unrun cases.
`report/summary.csv` gives each numeric metric by map/load/variant, and
`report/paired.csv` gives treatment-minus-reference differences, a deterministic
95% percentile bootstrap over independent task seeds (10,000 resamples), and
exploratory unadjusted sign tests. The primary report includes all three
pairwise condition comparisons. Other configuration settings must match.

Metrics include fixed-horizon throughput; arrivals and completions; final
backlog, backlog area and net backlog growth (measurement arrivals minus
measurement completions, also divided by 600); completed-task service mean
and p95 with sample size; planning time and failures; movement delays;
blocked/execution-conflict attempts; measured committed vertex/edge-swap
collisions; stall events and robot-ticks; eligible segment/report counts and
rates. A stall is the existing 20-tick no-progress indicator, not proven deadlock.
The backlog area retains the simulator's pre-movement reward timing.

Service times condition on tasks completed during measurement, including
warm-up arrivals. Cohort completion fraction considers measurement arrivals
completed by the horizon. Undefined means stay missing. All paired tables
list unusable seeds and expected pair counts. Where a subset is available,
its interval is explicitly conditional on those available pairs. Incomplete
measurement windows never supply a full-window comparison. `horizon_reached`
is expected fixed-horizon censoring; it does not mean a wall timeout or an
unobserved measurement window. Remaining tasks are always reported.

Two SHA-256 digests per episode cover the ordered task-arrival and hidden-state
traces, including warm-up. `report/matching.csv` checks these across complete
matched cases, including DQN repeats. Partial runs are marked incomplete;
a mismatch fails reporting. Observation streams may differ with robot paths.
The hashes verify realized task/congestion matching, not identical endogenous
sensor reports or movement attempts.

Oracle differences measure sensitivity to information. The current-state
oracle neither predicts future congestion nor optimizes the joint scheduler.
It can change heuristic assignment and routes in ways that worsen performance;
any such outcome must be retained and described without calling it an upper
bound. No held-out outcome may change settings, seed selection or checkpoints.

## Commands and budget

Use a fresh output directory for each new study. The runner requires committed
source/configs/inputs, exact equality to a tracked JSON grid and reserved
held-out seeds for `--purpose final`. Journals and case logs stay local;
CSV metrics, manifests, report tables and figures are the archive evidence.

```bash
# Validation only: 12 primary and 18 secondary cases, seed 9000.
uv run python -m mapf_warehouse.experiments e9 \
  --config configs/experiments/e9_primary_pilot.json \
  --output results/paper/e9/primary-pilot-v1 --budget-seconds 900 --plot
uv run python -m mapf_warehouse.experiments e9 --kind secondary \
  --config configs/experiments/e9_secondary_pilot.json \
  --output results/paper/e9/secondary-pilot-v1 --budget-seconds 650 --plot

# After approval and the source/config commit: conservative caps leave room
# for the validation pilots within the 2 h + 0.5 h Drop 7 allocations.
uv run python -m mapf_warehouse.experiments e9 --purpose final \
  --config configs/experiments/e9_system.json \
  --output results/paper/e9/primary-v1 --budget-seconds 6300 --plot
uv run python -m mapf_warehouse.experiments e9 --kind secondary --purpose final \
  --config configs/experiments/e9_secondary.json \
  --output results/paper/e9/secondary-v1 --budget-seconds 1150 --plot

# Report-only regeneration, without case logs or simulation:
uv run python -m mapf_warehouse.experiments e9 --stage report \
  --output results/paper/e9/primary-v1
uv run python -m mapf_warehouse.experiments e9 --stage report --kind secondary \
  --output results/paper/e9/secondary-v1
```

The episode and planning-call caps remain 120 and 5 seconds. Batch caps charge
all attempts; failures are retained and not silently rerun. Interrupted and
unstarted work can resume with `--resume` under matching source/input hashes.
The pilot projections and final outcomes belong in the
[acceptance record](drop07_acceptance.md). The figure is
`report/fig_e9_primary.png`/`.pdf`, with a secondary counterpart. Aggregate CSVs
and manifests alone regenerate them. A report rebuild is not a fresh-clone
reproduction, which remains Drop 10 work.
