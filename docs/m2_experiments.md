# M2 assignment experiments (Drop 5: E4–E5)

**Owner:** Soham Bagayatkar (module); updated 2026-11-24.
**Status:** all nine final training runs completed from source `fd1f18c`.
Selected checkpoints and the 330-case held-out grid are frozen in `0975472`;
all 330 cases and 90 decision replays completed. The
[acceptance record](drop05_acceptance.md) records the completed bounded core,
seven figures, evidence checks and unsupported superiority hypothesis.

## Questions

The proposal's assignment hypothesis is: *DQN beats greedy nearest-robot assignment
under heavy load and congestion; beating risk-aware greedy is the key test.* E4
records how tabular Q-learning, DQN and Double DQN learn. E5 compares their frozen
checkpoints with both greedy rules on held-out seeds, then checks transfer to the
two proposal maps. A negative result is a valid outcome and is reported as such.

## Decision problem

Each simulator tick allows one decision. The oldest pending task is assigned to one
of the c = 3 nearest idle robots (by A\* pickup distance), or the controller waits.
The reward is −(unfinished tasks) per transition, counted after the decision and
before movement, so the undiscounted episode return is minus the backlog area. The
learners optimise a discounted surrogate, and the discount γ is a validation-selected
hyperparameter. Evaluation always reports the undiscounted operational metrics.

Valid actions list the candidate robots nearest first, then Wait. A policy whose
scores tie (for example, a tabular policy in a state it never visited, where every
entry is 0) therefore picks the nearest robot, which is the nearest-greedy choice.

## Simulator and training environment

Training, validation and evaluation all use the shared simulator built by the
experiment runner (`runner.build_environment`). Its settings are:

- the 6×6 generated map with a 2×2 central obstacle and 4 robots;
- hidden aisle congestion from the generating HMM;
- live HMM risk from the learned M1-C3 model, using sparse proximity reports with 10% dropout;
- movement delay probability 0.2;
- rolling WHCA\* (window 8, replanning every step) with risk weight 0.3;
- a 100-step warm-up plus a 600-step measurement window, so 700 steps per episode.

Training uses the same 700-tick arrival horizon as evaluation. An unfinished
episode at that horizon is truncated and bootstrapped; a drained environment
reports a terminal transition. Evaluation uses a fixed window and never adds a drain. Loads alternate light, heavy, light, … across
training episodes, so every learner sees the same balanced schedule.

## Loads

The loads come from a validation-only capacity pilot of nearest-greedy, run before any learner was trained:
[`m2_capacity_pilot.json`](../configs/experiments/m2_capacity_pilot.json), output in
`results/paper/m2/capacity-pilot/`. It covers 10 rates × the 5 validation seeds.

| Arrival rate | Throughput / tick | Final backlog | Cohort completion | Mean service time |
|---:|---:|---:|---:|---:|
| 0.05 | 0.051 | 0.0 | 1.00 | 12.1 |
| 0.10 | 0.108 | 1.2 | 0.98 | 11.9 |
| 0.15 | 0.157 | 2.6 | 0.97 | 14.3 |
| 0.20 | 0.209 | 3.6 | 0.97 | 23.6 |
| 0.25 | 0.239 | 20.8 | 0.87 | 59.7 |
| 0.30 | 0.254 | 48.6 | 0.75 | 91.1 |
| 0.35 | 0.243 | 93.8 | 0.59 | 141.3 |
| 0.40 | 0.250 | 119.4 | 0.53 | 158.0 |
| 0.50 | 0.249 | 179.2 | 0.43 | 190.9 |
| 0.60 | 0.240 | 256.0 | 0.30 | 238.9 |

Nearest-greedy's throughput saturates at **μ ≈ 0.247 tasks/tick**, the mean over rates 0.3–0.6.
The loads follow a rule declared before training: light ≈ 0.33μ and heavy ≈ 0.9μ, rounded to two decimals.
That gives **light = 0.08** and **heavy = 0.22**.

The heavier load is near the capacity estimate from this short pilot. The
finite 700-tick runs do not establish stability or bounded backlog over longer
operation. Both loads were fixed in the learner pilot before held-out evaluation.

Proposal-map transfer reuses the system grid's loads (0.005 and 0.05 tasks/tick).
Those were chosen in the Drop 3 capacity pilot.

## Learners

| Learner | State and action representation | Notes |
|---|---|---|
| Tabular Q | Discretised queue, backlog, idle/busy counts, horizon phase, task age and mean risk; per-candidate distance, risk and idle bins | Entries start at 0, so unvisited actions look optimistic during training and fall back to nearest-greedy when every entry ties |
| DQN | One shared network scores each candidate from 7 normalised global features plus 3 candidate features; a separate network scores Wait from the global features | Experience replay, target network, ε-greedy |
| Double DQN | As DQN | The online network selects the next action; the target network evaluates it |

Exploration decays linearly (DQN) or geometrically (tabular) from 1.0 to 0.05 over the first half of training.

The frozen final neural settings are a 32-unit hidden layer in each scorer,
Adam learning rate 0.001, discount 0.99, replay capacity 10,000, minibatch 32,
and target synchronization every 100 updates. They use the original squared
TD-error loss, reward scale 1 and no gradient clipping. Both neural learners
use 350,000 exploration-decay decisions for the 1,000 × 700-tick schedule.
Tabular Q uses learning rate 0.1 and discount 0.95. The rejected pilot variants
are described below; their settings must not be attributed to the final models.

## Code changes in Drop 5

- **Exploration counter.** `DQNAgent.select_action` previously advanced its decision counter, and therefore its ε schedule, on greedy calls too. Greedy evaluation in the old runners never resumed training, so earlier results are unaffected. Mid-training validation here would have shifted the schedule. Greedy calls now leave it unchanged; a test covers this.
- **Opt-in stability options** (defaults reproduce the original agent):
  - a training-only positive reward scale, which leaves the optimal policy unchanged;
  - Huber loss on the TD error;
  - global gradient-norm clipping.

  Checkpoints record these settings for provenance. Pre-Drop-5 checkpoints still load.
- **Tabular checkpoints** are written as JSON in the format the harness reads.
- **Runners:**
  - `m2_train` trains every learner/seed pair under per-run and total wall limits, keeps partial logs on timeout and resumes after interruption.
  - `m2_eval` generates the held-out case list, runs it through the shared batch runner and computes decision diagnostics.
  - `m2_report` writes the tables and figures.

## Seed discipline

| Use | Seeds |
|---|---|
| Training repeats | 10000, 10001, 10002. Each episode seed is `sha256(f"{seed}:m2-train-episode-{i}")`, checked against every reserved seed |
| Hyperparameter and checkpoint selection | Validation seeds 9000–9004, under both loads |
| Held-out evaluation | 20000–20004, never used for training or selection |

Smoke runs and tests evaluate on validation seed 9001, never on held-out seeds.

## Corrective cycle (validation-only pilot)

The budget allows one bounded corrective cycle. The pilot
([`m2_pilot.json`](../configs/experiments/m2_pilot.json)) trains one seed (10000)
for 300 episodes and validates every 25 episodes. It covers:

- tabular Q with γ ∈ {0.95, 0.99};
- DQN and Double DQN with their original defaults;
- DQN and Double DQN with the stabilised settings at γ ∈ {0.99, 0.95, 0.90}.

The stabilised settings are learning rate 5×10⁻⁴, batch 64, replay 50,000, target sync
every 500 updates, reward scale 0.1, Huber δ = 1 and gradient-norm clip 10.

The discount axis tests a proposed explanation for excessive waiting. With
a constant negative reward, γ=.99 produces a discounted magnitude about 100
times one-step reward; this motivates checking smaller discounts. Actual
action-value gaps depend on dynamics and the fitted network. The pilot does
not establish that value scale alone causes waiting.

**Selection rule (declared before the pilot ran):** for each algorithm, keep the
configuration whose best validation checkpoint has the highest validation mean
reward. A difference of 1% or less counts as a tie, broken in favour of the
configuration closer to the original.

All ten pilot variants completed 300 episodes on seed 10000, taking 2,062.1
summed training-run seconds. The capacity pilot took 12.5 seconds. The initial
pilot baseline-validation/setup cost was not separately metered; the final
runner now charges baseline validation and diagnostic replays to its budgets.

The [recorded selection](../results/paper/m2/pilot-v1/report/pilot_selection.json)
retains tabular γ=.95 and the original DQN/Double-DQN hyperparameters. Best
validation mean rewards were −2,299.6, −2,607.6 and −2,705.3, versus nearest
−2,970.8 and risk-aware greedy −2,663.0. These are checkpoint-selection scores
on one training seed, not held-out evidence. None of the stabilization variants
won. Their code, settings and negative results are retained.

Pilot manifests preserve their original dirty-source hashes. Later changes
improve atomic checkpoint naming, budget accounting, reports and tests; the
learner update equations, pilot observations and selection rule are unchanged.
The final study is [m2_study.json](../configs/experiments/m2_study.json).

## Final design (frozen after the pilot)

- **E4:** the selected configuration of each learner is trained for 1,000 episodes on
  each of the three training seeds and validated every 50 episodes. The learning curves
  show the validation mean reward and the wait rate when an assignment was possible,
  with bands spanning all training seeds.
- **E5:** the selected (best-validation) checkpoint of every training run is evaluated,
  alongside nearest-greedy and risk-aware greedy. No seed is filtered out.
  - **Grid:** the small map under both loads, plus both proposal maps under the transfer loads.
  - **Cases:** 3 settings × 2 loads × 5 held-out seeds × 11 policies = 330.
- **Inference:** learned-policy metrics are averaged over the three training seeds
  within each held-out seed, then compared on the same seed with
  **both nearest and risk-aware greedy**: a paired bootstrap 95%
  interval plus an exact sign test, with n = 5 seeds per cell. A task-seed mean
  requires all three trained repeats, and any missing pair suppresses inference
  for that cell. Undefined service time (no completions) stays explicit. Tests
  are exploratory, unadjusted and low-resolution with only five task seeds.
- **Metrics:** throughput over the measurement window, backlog area, mean service time
  of completed tasks (conditional on completion, reported with backlog and completion
  fraction), and decision diagnostics on the small map. The diagnostics are the wait rate
  when an assignment was possible, agreement with nearest-greedy, and table coverage.

Decision diagnostics average per-episode rates within each learner/load cell
(three training seeds × five task seeds). Agreement compares the nearest
choice on the learned policy's own decision context, without executing that
counterfactual action. Table coverage means **at least one valid action** has
a learned entry; it does not mean every action has been learned. These
diagnostics include warm-up ticks, unlike the primary operational metrics.

**Transfer caveat:** the tabular learner and both DQNs were trained only on the 6×6 map.
On the proposal maps, pickup distances can exceed the training range. The tabular
policy may fall back to nearest-greedy through its tie-break, which is not
learned behaviour. Table coverage and counterfactual nearest-choice agreement
are measured on the small map; the frequency of fallback on the proposal maps
is not established by those diagnostics.

## Commands

```bash
# Validation-only capacity pilot and corrective-cycle pilot (already run)
uv run python -m mapf_warehouse.experiments assignment \
  --config configs/experiments/m2_capacity_pilot.json --purpose pilot \
  --output results/paper/m2/capacity-pilot --budget-seconds 600
uv run python -m mapf_warehouse.experiments m2 --stage train \
  --config configs/experiments/m2_pilot.json --purpose pilot \
  --output results/paper/m2/pilot-v1 --plot

# Final training from the committed config (completed; use a new output directory to rerun)
uv run python -m mapf_warehouse.experiments m2 --stage train \
  --config configs/experiments/m2_study.json --purpose final \
  --output results/paper/m2/train-v1 --plot

# Freeze the held-out case list (commit it, with the selected checkpoints, before evaluating)
uv run python -m mapf_warehouse.experiments m2 --stage eval-config \
  --config configs/experiments/m2_study.json --training-output results/paper/m2/train-v1 \
  --write configs/experiments/m2_e5_evaluation.json

# Held-out evaluation, then tables and figures
uv run python -m mapf_warehouse.experiments m2 --stage evaluate \
  --config configs/experiments/m2_e5_evaluation.json --purpose final \
  --output results/paper/m2/e5-v1 --budget-seconds 6600
uv run python -m mapf_warehouse.experiments m2 --stage report \
  --training-output results/paper/m2/train-v1 --evaluation-output results/paper/m2/e5-v1
```

`--smoke` runs the whole training stage in a few seconds on validation seeds.


## Limits, failure retention and reproduction

Final training has a 5,400-second batch budget and 1,800 seconds per learner/seed.
E5 evaluation, including diagnostic replays, has a 6,600-second budget. Together
with the 2,074.7 metered pilot seconds, these caps leave about 325 seconds of the
four-hour allocation for the earlier unmetered baseline/setup work. Pilot timing
projected about 68 minutes for nine 1,000-episode training runs; actual final
training, including baseline validation, took **3,850.4 seconds (64.2 minutes)**.
All nine runs completed 1,000 episodes. Evaluation and decision replays used
4,427.1 seconds of their 6,600-second cap, with all 330 cases and 90 replays
complete. Total metered pilot/training/evaluation runtime was 172.5 minutes;
the early pilot's unmetered baseline/setup overhead remains disclosed.

Checkpoint selection uses the entire 700-tick validation return; E5 operational
metrics exclude the 100-tick warm-up. Metrics use unscaled simulator rewards.
`horizon_reached` means the fixed measurement window finished with unfinished
tasks; it is distinct from a wall timeout or incomplete measurement. Service
times include tasks completed during measurement, including any that arrived
during warm-up. Cohort completion instead uses arrivals during measurement.
Positive training reward scaling leaves an exact discounted objective's policy
ordering unchanged, but can change an approximate learner's optimization.

Interrupted training restarts the affected learner/seed in a new attempt,
charging an unknown interrupted runtime conservatively at its run limit.
Evaluation checkpoints do not contain optimizer moments/replay for exact
mid-episode continuation. Previously completed attempts are never silently
retrained. Frozen E5 generation refuses a missing training checkpoint.

Only complete training-seed groups enter learning-curve bands, which show
minimum-to-maximum across the three seeds, not confidence intervals. Decision
replays have per-episode and shared-budget deadlines, incremental records and
explicit failure statuses. They do not consume new task seeds.

Per-case tick/task logs are retained locally and ignored by Git to keep the
archive manageable. The committed `episodes.csv`, manifests, selected models,
training/validation CSVs and diagnostic tables regenerate the reports without
training or evaluation. Resuming evaluation requires the local per-case files;
a fresh clone can regenerate reports or execute a new run in a fresh directory.
