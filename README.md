# MAPF Warehouse

A Python research project for multi-robot warehouse routing under uncertain,
changing aisle congestion. The proposal combines probabilistic estimation,
task assignment, and multi-agent path finding (MAPF) in a shared simulator.

## System overview

The simulator advances hidden congestion states for aisle segments. Robots
report noisy observations only for nearby segments; reports may be missing.
Module 1 filters those reports into segment beliefs and a cell-level risk map.
Module 2 manages Poisson pickup/delivery arrivals and assigns the oldest task
to an idle robot or waits. Module 3 plans routes and resolves multi-robot
movement conflicts. Hidden congestion is used by simulation and evaluation;
operational assignment policies receive the M1 risk estimate, while an oracle
condition may provide true state to the planner cost callback only.

| Module | Responsibility | Main interfaces | Proposal owner |
|---|---|---|---|
| 1 — Probabilistic estimation | HMM filtering and Baum–Welch learning; missing reports; segment-level beliefs projected to cell risk | `RiskMap.risk(position)`, `RiskMap.update(position, report)`, learned model JSON | Adithya Anand |
| 2 — Task assignment | FIFO task queue, valid actions, greedy/tabular/DQN/Double-DQN policies, backlog reward | `TaskAssignmentEnvironment.decision_context()`, `.valid_actions()`, `.step(action)` | Soham Bagayatkar |
| 3 — Routing | A*, prioritized CA*, WHCA*, ECBS/CBS, risk-aware path costs and rolling execution | `plan_whca_window(...)`, `plan_rolling_window_with_risk_map(...)` | Minseong Kim |

The current shared execution path is exercised by
[`examples/run_submission_step7_end_to_end.py`](examples/run_submission_step7_end_to_end.py).
It updates M1 from sparse reports, assigns tasks with M2, and executes rolling
WHCA* plans with hidden congestion delay/blockage on both proposal maps.
See [`docs/architecture.md`](docs/architecture.md) for the component diagram and
[`docs/module_interfaces.md`](docs/module_interfaces.md) for callback and
state-visibility contracts.

## Current evidence and limits

- **Module 1:** synthetic-data baselines, robustness, learned HMM, routing
  integration, and sparse-report revalidation are documented in
  [`docs/module1_handoff.md`](docs/module1_handoff.md) and
  [`docs/m1_sparse_report_revalidation.md`](docs/m1_sparse_report_revalidation.md).
  Proposal-map sparse sensing reaches fewer than 1% of segment-ticks; real
  sensor calibration is not available, and sparse Baum–Welch convergence is
  weak.
- **Module 2:** policy comparisons, reward correction, proposal-map experiments,
  live simulation sensitivity, and limitations are indexed in
  [`docs/submission_inventory.md`](docs/submission_inventory.md). DQN and
  Double-DQN do not beat the greedy baseline in the current bounded samples.
- **Module 3:** proposal-map benchmarks and congestion execution are in
  [`docs/m3_d5_proposal_map_benchmark.md`](docs/m3_d5_proposal_map_benchmark.md)
  and [`docs/m3_congested_execution_step5.md`](docs/m3_congested_execution_step5.md).
  Weighted ECBS under congestion remains unmeasured due runtime.
- **End-to-end:** the two-seed result and one censored oracle run are in
  [`docs/end_to_end_step7.md`](docs/end_to_end_step7.md). Do not interpret these
  small samples as statistical evidence or deployment validation.
- **Consolidated assessment:** see
  [`docs/submission_readiness_report.md`](docs/submission_readiness_report.md)
  for current completion status, reproducibility, and open gaps.

## Setup

Requires Python 3.11 or later and `uv`. Dependencies are declared in
`pyproject.toml` and locked in `uv.lock`. DQN/Double-DQN use the project's
NumPy implementation; PyTorch is not required.

```powershell
# From the repository root
uv sync
uv run pytest -q -p no:cacheprovider
uv run ruff check src tests
```

For an already provisioned offline environment:

```powershell
uv sync --offline
uv run --offline --no-sync pytest -q -p no:cacheprovider
```

The last full regression recorded for the current implementation passed **245
tests**. Scoped Ruff passed on the Step 6/7 runners, assignment environment,
and assignment tests. Repository-wide `ruff check .` currently reports 14
findings in older experiment scripts; see the submission-readiness report.

## Data and saved artifacts

The two proposal maps and scenario sets are in `data/movingai/`. Map segment
mappings are in `results/m3_d5_proposal_maps/segment_mappings/`. The learned
M1-C3 HMM parameters are saved at
`results/hmm_segment_learning_m1_c3/learned_model.json`.

Key current result directories:

| Evidence | Location |
|---|---|
| M1 baselines, robustness, learning, and sparse reports | `results/drop3d_baselines/`, `results/hmm_estimation_robustness_m1_c2/`, `results/hmm_segment_learning_m1_c3/`, `results/m1_sparse_proposal_maps/` |
| M2 policy evaluation and live shared simulation | `results/assignment_experiments/m2_d4_multiseed_reward_fix/`, `results/assignment_experiments/m2_d5_proposal_maps_reward_fix/`, `results/assignment_experiments/m2_step6_shared_simulation/` |
| M3 proposal maps and congestion execution | `results/m3_d5_proposal_maps/`, `results/m3_congested_execution/` |
| End-to-end proposal-map runs | `results/end_to_end_step7/` |

`docs/submission_inventory.md` distinguishes authoritative results, older
snapshots, and incomplete exploratory outputs. Historical reports are kept for
traceability; their dated banners identify claims superseded by later runs.

## Reproduce key evaluations

```powershell
# M1 sparse proposal-map revalidation
uv run --offline --no-sync python examples/evaluate_m1_sparse_proposal_maps.py

# M2 shared-simulator sensitivity (210 episodes)
uv run --offline --no-sync python examples/run_m2_step6_shared_simulation.py

# M3 congestion execution benchmark
uv run --offline --no-sync python examples/evaluate_m3_congested_execution.py `
  --scenario-sets 1 --agents 2 --delay-probability 0.2 `
  --missing-probability 0.1 --risk-weights 0 5 --window-sizes 8 16 `
  --max-steps 500 --ecbs-max-high-level-nodes 25 `
  --output-dir results/m3_congested_execution

# Full M1 + M2 + M3 comparison on both proposal maps
uv run --offline --no-sync python examples/run_submission_step7_end_to_end.py
```

These commands may take several minutes. The scripts write CSV/JSON outputs to
the result directories listed above. Seeds and parameters are recorded in
`experiment_config.json` where applicable. Capped episodes are censored; read
the report and per-episode files before comparing means.

## Legacy files

`src/mapf_warehouse/simulation/metrics.py` and
`src/mapf_warehouse/simulation/report_generator.py` are empty placeholders and
have no call sites. The root-level `apply_*_fix.py` and
`fix_reporting_ruff.py` files are one-off source-edit scripts, not project
commands. They are preserved in the working tree for traceability but are not
part of the tested runtime or recommended release archive.
