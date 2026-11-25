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
  In Step 7 task-driven runs, fewer than 1% of segment-ticks are eligible for
  reports; the separate random-walk patrol fixture reaches 3.25–3.90% eligibility.
  Real sensor calibration is not available, and sparse Baum–Welch convergence
  is weak.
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
- **Original assessment:** see
  [`docs/submission_readiness_report.md`](docs/submission_readiness_report.md)
  for the pre-drop findings. The completion plan below tracks current gaps.
- **Completion plan:** the remaining work toward the final paper (due
  15 December 2026) is tracked drop by drop in
  [`docs/completion_plan.md`](docs/completion_plan.md). The original proposal
  is [`docs/proposal.pdf`](docs/proposal.pdf).
- **Drop 1 planning:** the [proposal checklist](docs/proposal_traceability.md),
  [experiment scope and budget](docs/experiment_budget.md), and
  [paper outline](paper/outline.md) define the next work. The
  [Drop 1 acceptance record](docs/drop01_acceptance.md) separates the already
  committed hygiene pass from the separately committed planning supplement.
- **Drop 2 routing:** goal reservations are corrected, ECBS now has a bounded
  window backend, and execution records operational stalls and checks committed
  collisions. All 110 historical CA* cases return valid solutions. The
  [Drop 2 acceptance record](docs/drop02_acceptance.md) defines the objective,
  limits and verification. Broader performance evaluations remain pending.
- **Drop 3 harness:** shared metrics, timeouts, resumable manifests, paired
  statistics and plotting are verified. See the [harness guide](docs/experiment_harness.md)
  and [acceptance record](docs/drop03_acceptance.md). The 24-case timing pilot
  is saved; the 120-case held-out system grid is prepared but has not run.
- **Drop 4 M1:** matched estimator, learning and coverage studies now share
  saved observations and seed-level analysis. See the [methods](docs/m1_experiments.md)
  and [acceptance record](docs/drop04_acceptance.md). The five-seed held-out
  study completed all 245 jobs on both maps, with nine PNG/PDF figures.
  Validation, nonconvergence and high-noise failures remain recorded.
- **Drop 5 M2:** shared-simulator training and paired policy comparisons are
  complete for the frozen core: nine 1,000-episode training runs, 330 held-out
  cases, 90 decision replays and seven PNG/PDF figures. See the
  [methods](docs/m2_experiments.md) and [acceptance record](docs/drop05_acceptance.md).
  DQN/Double DQN did not beat both greedy baselines under heavy load; all
  negative results and unfinished-task counts are retained.
- **Drop 6 M3:** the held-out routing core is complete: 280 live one-shot
  episodes (E6), 160 one-factor sweep episodes and a replication of the
  historical high-`beta` failure (E7), and 500 small-window CBS references
  (E8), with five PNG/PDF figures. See the [methods](docs/m3_experiments.md)
  and [acceptance record](docs/drop06_acceptance.md). Planner choice changed
  runtime more than path cost; `beta = 0.3` with live M1 risk cut the sum of
  costs by 6–8%. A lone robot with fixed risk always arrives when
  `beta * (risk range) < 1`; above that bound the finite window can postpone a
  risky crossing without limit. Seven capped episodes are retained.

- **Drop 7 system:** the 120-case primary E9 comparison (no risk, HMM risk and a
  current-state oracle on both maps, two loads, ten seeds) and 36 focused
  heavy-load cases ran from committed source. See the [methods](docs/system_experiments.md)
  and [acceptance record](docs/drop07_acceptance.md). Under heavy load the HMM
  risk map cut blocked entries by 14–28% and delays by 7–11% but did not raise
  throughput detectably; the oracle did not dominate the estimate.
- **Drops 8–9 paper:** a full 12-page AAAI-27 draft in [`paper/`](paper/README.md)
  with methods, all study results, a discussion, limitations and conclusion.
  `uv run python paper/figures.py` redraws its figures from the frozen CSVs and
  `python3 paper/build.py --tex-bin <TeX Live bin>` compiles it. Contribution
  statements await each author's confirmation; see the
  [Drop 9 record](docs/drop09_acceptance.md).

## Setup

Requires Python 3.11 or later and `uv`. Dependencies are declared in
`pyproject.toml` and locked in `uv.lock`. DQN/Double-DQN use the project's
NumPy implementation; PyTorch is not required.

The commands below work unchanged in bash, zsh and PowerShell.

```bash
# From the repository root
uv sync
uv run pytest -q -p no:cacheprovider
uv run ruff check .
```

For an already provisioned offline environment:

```bash
uv sync --offline
uv run --offline --no-sync pytest -q -p no:cacheprovider
```

The full test suite passes (366 tests) and `ruff check .` reports no findings
across the repository.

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
| Drop 2 CA* correctness regression | `results/drop02_routing/` |
| Drop 3 validation pilots and provenance | `results/paper/drop03/` |
| Drop 4 matched M1 studies, models and figures | `results/paper/m1/` |
| Drop 5 M2 training, held-out comparison and figures | `results/paper/m2/` |
| Drop 6 M3 routing pilots and studies | `results/paper/m3/` |
| Drop 7 E9 pilots and held-out system studies | `results/paper/e9/` |
| End-to-end proposal-map runs | `results/end_to_end_step7/` |

`docs/submission_inventory.md` distinguishes authoritative results, older
snapshots, and incomplete exploratory outputs. Historical reports are kept for
traceability; their dated banners identify claims superseded by later runs.
Drop 2 changes routing semantics: `planner="ecbs"` now searches a finite window;
`"ecbs_full_trip"` names the older solve-to-goal approach. Historical outputs
remain tied to their earlier source, and must not be labeled as new-backend results.

## Reproduce key evaluations

Use the new harness for shared-simulator experiments:

```bash
uv run python -m mapf_warehouse.experiments system --smoke
uv run python -m mapf_warehouse.experiments assignment --smoke
uv run python -m mapf_warehouse.experiments routing --smoke
uv run python -m mapf_warehouse.experiments sensing --smoke
uv run python -m mapf_warehouse.experiments m3 --smoke --plot
```

These create fresh directories under `results/paper/`. See the
[harness guide](docs/experiment_harness.md) for config files, resume and final-run
gates. The older commands below reproduce historical runner workflows and
may overwrite their named output directories; use a separate checkout when
retaining historical evidence.

```bash
# M1 sparse proposal-map revalidation
uv run --offline --no-sync python examples/evaluate_m1_sparse_proposal_maps.py

# M2 shared-simulator sensitivity (210 episodes)
uv run --offline --no-sync python examples/run_m2_step6_shared_simulation.py

# M3 congestion execution benchmark
uv run --offline --no-sync python examples/evaluate_m3_congested_execution.py \
  --scenario-sets 1 --agents 2 --delay-probability 0.2 \
  --missing-probability 0.1 --risk-weights 0 5 --window-sizes 8 16 \
  --max-steps 500 --ecbs-max-high-level-nodes 25 \
  --output-dir results/m3_congested_execution

# Full M1 + M2 + M3 comparison on both proposal maps
uv run --offline --no-sync python examples/run_submission_step7_end_to_end.py
```

In PowerShell, replace each trailing `\` with a backtick.

These commands may take several minutes. The scripts write CSV/JSON outputs to
the result directories listed above. Seeds and parameters are recorded in
`experiment_config.json` where applicable. Capped episodes are censored; read
the report and per-episode files before comparing means.

## Repository history

Backup copies of experiment scripts and empty placeholder files were removed
in Drop 1 of the completion plan. They remain available at the
`baseline-pre-drops` tag.
