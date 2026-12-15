# Shared experiment harness

Drop 3 introduces `mapf_warehouse.experiments`. The four registered profiles
(`system`, `assignment`, `routing`, `sensing`) exercise the common evaluation
loop. The full E1–E9 estimator, training and routing studies are built on it in
Drops 4–7; running a profile smoke check does not complete those studies.

## Commands

Run from the repository root after `uv sync`:

```bash
uv run python -m mapf_warehouse.experiments system --smoke
uv run python -m mapf_warehouse.experiments assignment --smoke
uv run python -m mapf_warehouse.experiments routing --smoke
uv run python -m mapf_warehouse.experiments sensing --smoke --plot

# Explicit validation configuration and a new output directory
uv run python -m mapf_warehouse.experiments system \
  --config configs/experiments/drop03_capacity_pilot.json \
  --output results/paper/system/my-capacity-pilot --budget-seconds 600

# Resume with identical code, inputs, software and configuration
uv run python -m mapf_warehouse.experiments system \
  --config configs/experiments/drop03_capacity_pilot.json \
  --output results/paper/system/my-capacity-pilot --budget-seconds 600 --resume
```

Without `--output`, the CLI creates a unique UTC run directory under
`results/paper/<profile>/`. Existing directories cannot be overwritten. Use
`--plot` to export a PNG and PDF of complete paired comparisons. Smokes use
validation seed 9000, small maps and six measurement steps. Non-smoke defaults
are **pilots**, not final research results.

The final E9 runs used the `e9` subcommand, not `system`; the full commands
and their outputs are in [system_experiments.md](system_experiments.md). The
primary run was:

```bash
uv run python -m mapf_warehouse.experiments e9 --purpose final \
  --config configs/experiments/e9_system.json \
  --output results/paper/e9/primary-v1 --budget-seconds 6300 --plot
```

Every `--purpose final` command refuses uncommitted source/config/input
changes, non-evaluation seeds, or a batch that does not exactly match a
committed JSON configuration.

## Configuration and policy boundary

[`EpisodeConfig`](../src/mapf_warehouse/experiments/config.py) records the map,
scenario, fleet, Poisson task rate, HMM transition/emission/initial probabilities,
risk model, sensing/dropout and delay settings, policy/checkpoint, planner,
window/commit interval, ECBS weight/node cap, risk/wait costs, horizons, seeds,
stall threshold and wall limits. JSON lists become immutable HMM tuples on
load. Invalid values and learned policies without checkpoints fail early.

The generated map is the existing 6×6 four-obstacle fixture. Proposal-map starts
are the first unique passable starts in the selected scenario, and segment
mappings come from the existing validated CSVs. Input and model hashes identify
the actual files used. With `risk_model_path=null`, the estimator uses the known
generating parameters; this must not be described as learned estimation.

Policy names are `nearest`, `risk_aware`, `tabular`, `dqn` and `double_dqn`.
The runner always calls `select_action(..., explore=False)` and never trains or
updates replay. DQN checkpoints use the existing NPZ format and an explicit
hidden size. A tabular checkpoint is JSON with `q_values` rows containing
`state` and `action` lists and a numeric `value`. Training remains Drop 5 work.

Risk conditions are `no_risk`, `hmm_risk`, `oracle_planner` and `oracle_system`.
The last two are explicitly marked evaluation-only interventions. The system
oracle supplies current-state risk to assignment and routing; the planner
oracle retains HMM assignment features. At tick zero both use a prior because
no hidden state has been sampled. Assignment sees information available at
the decision tick; movement planning sees the next sensing update inside
`step`. Neither oracle reveals future states or optimal actions. HMM filtering
continues to consume only the same permitted noisy reports.

The environment now accepts `rolling_commit_steps=h` and `ecbs_weight`. It
reuses at most h planned moves, replanning earlier if task/yield goals change
or blockage/delay makes observed positions differ from the plan. Default h=1
preserves the existing call schedule. `planner_called` separates planner
invocations from inexpensive committed-prefix reuse. Reset clears the cache.

## Measurement rules

Arrivals run through `warmup_steps + measurement_steps`. Measurement includes
ticks **(warmup, warmup + measurement]**. Optional drain steps follow with no
new arrivals. `max_steps` is a separate safety cap. The environment cannot end
before the arrival horizon, so even an empty workload has the requested fixed
measurement denominator.

| Output | Definition |
|---|---|
| `throughput_per_tick` | Completions during the complete measurement interval / requested measurement steps. `null` if that interval was not observed in full. |
| `observed_throughput_per_tick` | Partial-interval diagnostic when a cap or timeout interrupts measurement. |
| `measurement_arrivals`, `measurement_completions`, `measurement_backlog` | Arrivals, departures and final unfinished count for the measurement interval. Departures may include warm-up tasks. |
| `cohort_completion_fraction` | Fraction of tasks arriving during measurement that finish by its end. |
| `measurement_backlog_area` | Sum of unfinished tasks after assignment and before movement, using the existing reward timing. |
| `mean_service_time_completed`, `p95_service_time_completed` | Arrival-to-completion time for tasks completing during measurement; conditional on completion, with sample size and backlog reported. P95 uses NumPy's linear quantile. |
| `tasks_generated`, `tasks_completed`, `tasks_remaining` | Whole observed episode, including warm-up and any drain. |
| `mean_planning_seconds_per_step` | Planning/cache-check time divided by observed measurement steps. Wall runtime is recorded separately. |
| `measurement_*` execution/stall fields | Sums of per-tick attempts, delays, planner calls/failures, actual collision checks, stall entries and stalled-robot counts; cumulative counters are not repeatedly summed. |
| `eligibility_rate` | Eligible segment-ticks / all segment-ticks during measurement. |
| `report_rate_when_eligible` | Nonmissing reports / eligible segment-ticks, separate from proximity coverage. |
| `estimator_*` | Optional accuracy, categorical log loss and multiclass Brier score across measured segment-ticks; diagnostic scores, not independent inference units. |

See [Drop 2](drop02_acceptance.md) for the stall definition and collision
invariant. A long valid detour can register a stall. Neither a stall nor a
timeout proves deadlock or infeasibility. `horizon_reached` with remaining
tasks is an intended fixed-period cutoff, distinct from `step_cap`,
`drain_cap`, `planning_timeout`, `episode_timeout`, `budget_timeout` and
unexpected `error`. Only `complete` means the episode actually drained.

## Provenance, deadlines and resume

Each directory contains:

- `config.json` and `manifest.json`: complete grid, per-case states and attempts,
  source commit/dirty state, source/input SHA-256 hashes, software/platform,
  command, named seeds and total runner budget.
- `episodes.csv`: one row for every planned case, including `not_run_budget`.
- `cases/<id>/attempt-NNN/`: immutable completed `result.json`, task and tick
  CSVs, plus a flushed `events.jsonl` journal for interrupted work.
- `comparisons.json`: paired summaries, or explicit incomplete-pair diagnostics.

Resume requires the same config, source and input hashes, Python and package
versions. Completed failures/timeouts are retained. A result written just
before an interruption is recovered; an interrupted attempt without a result
is kept and rerun separately. Its unknown cost is conservatively charged as one episode
allowance. A kernel lock prevents concurrent writers. The budget applies
across resumed invocations; an explicitly larger total can release cases marked
`not_run_budget`. A failure midway through a transition never becomes a
completed tick in the recorded metrics.

Terminal cases must retain their local result files to resume. If an archive
has removed those files, resume stops before rewriting its manifest or compact
tables. Use report-only regeneration for archived studies, or a new output
directory to rerun them. This guard also applies to M1 and M3 studies.

Wall deadlines use nested POSIX timers in the main thread. They interrupt
Python routing search and preserve the earlier of episode/batch/routing
limits. This implementation supports **macOS and Linux**, and fails explicitly
on unsupported thread/platform use. It is not a hard OS kill guarantee for an
uninterruptible native extension. Windows timeout support remains a portability
limitation; default library behavior without a configured deadline is unchanged.

## Pairing and inference

[`protocol.json`](../configs/experiments/protocol.json) separates training,
validation/smoke and held-out evaluation seeds. The existing hierarchical seed
derivation produces separate task, hidden-state, emission, dropout, movement
and policy streams. Per-tick task-arrival and hidden-state digests verify
exogenous matching across conditions. Sensor and movement draw consumption
depends on exposure, so different trajectories can produce different reports
and delays even with the same stream seed.

`paired_summary(reference, treatment)` takes mappings keyed by independent
seed/scenario units and computes **treatment minus reference**, a seeded
percentile bootstrap interval, and an exact two-sided binomial sign test.
Exact ties are excluded from the sign test; all ties give p=1. With one pair,
the interval is explicitly unavailable. Nonfinite values and mismatched keys
are errors. Average nested training repeats within each task seed before using
this helper; it does not implement a hierarchical training-seed bootstrap.

`compare_results` groups matched configurations and refuses inference if any
expected pair lacks a complete measurement. It records unusable seeds rather
than silently dropping timeouts. Confidence intervals from two pilot seeds
are descriptive checks, not strong research evidence. The plotting helper
uses one Matplotlib style and exports standalone PNG/PDF files.

## Module studies built on the harness

M1 (Drop 4) and M2 (Drop 5) add their own stages on top of these interfaces:

- `m1`: estimator, learning and sensing studies; see [m1_experiments.md](m1_experiments.md).
- `m2 --stage train|eval-config|evaluate|report`: learner training on the small map with
  validation-selected checkpoints, a frozen held-out case list, evaluation through
  `run_batch` plus decision diagnostics, and E4/E5 figures. See
  [m2_experiments.md](m2_experiments.md). Training records each run's status
  (`complete`, `training_timeout`, `budget_timeout`, `not_run_budget`, `error`) and
  keeps partial logs and checkpoints when a run is cut off.
- `m3 [--stage report]`: one-shot routing under live congestion (E6), one-factor
  routing sweeps and the static-risk replication (E7), and small-window CBS
  references (E8). It reuses the shared execution rules, stall monitor,
  provenance, deadline, statistics and plotting helpers. See
  [m3_experiments.md](m3_experiments.md).
