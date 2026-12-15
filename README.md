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
operational policies receive the M1 risk estimate. Evaluation-only oracle
conditions supply the current hidden state to the planner alone or to both
assignment and routing.

| Module | Responsibility | Main interfaces | Proposal owner |
|---|---|---|---|
| 1 — Probabilistic estimation | HMM filtering and Baum–Welch learning; missing reports; segment-level beliefs projected to cell risk | `RiskMap.risk(position)`, `RiskMap.update(position, report)`, learned model JSON | Adithya Anand |
| 2 — Task assignment | FIFO task queue, greedy/tabular/DQN/Double-DQN policies, revised learners on a greedy prior, ES for Wait decisions, backlog reward | `TaskAssignmentEnvironment.decision_context()`, `.valid_actions()`, `.step(action)` | Soham Bagayatkar |
| 3 — Routing | A*, prioritized CA*, WHCA*, ECBS/CBS, risk-aware path costs and rolling execution | `plan_whca_window(...)`, `plan_rolling_window_with_risk_map(...)` | Minseong Kim |

The current shared execution path is exercised by
[`examples/run_submission_step7_end_to_end.py`](examples/run_submission_step7_end_to_end.py).
It updates M1 from sparse reports, assigns tasks with M2, and executes rolling
WHCA* plans with hidden congestion delay/blockage on both proposal maps.
See [`docs/architecture.md`](docs/architecture.md) for the component diagram and
[`docs/module_interfaces.md`](docs/module_interfaces.md) for callback and
state-visibility contracts.

## Paper and final results

The course report is [`paper/main.tex`](paper/main.tex) (AAAI-27 format).
Its results and review are complete. The December 15 author confirmation is
recorded in the [Drop 19 handoff](docs/handoff/drop-19_claude.md); the paper
includes the confirmed contributions and joint ES/E5b work.
The original studies cover M1 estimation (E1–E3), M2 assignment (E4–E5),
M3 routing (E6–E8) and the integrated system (E9). None of the four original
proposal hypotheses holds as stated:

- Known-parameter HMM filtering has the lowest mean log loss and Brier score, but Baum–Welch
  learning from noisy unlabeled reports fails, and sparse sensing keeps
  map-wide estimates near the prior.
- The original DQN and Double DQN do not beat greedy assignment under heavy load.
- Planner choice changes computation more than path cost. A risk weight of
  0.3 cuts executed path cost by 6–8%; large weights make finite windows
  postpone risky crossings without limit (a proved arrival bound explains why).
- In the full system, the HMM risk map cuts blocked entries by 14–28% and
  delays by 7–11% under heavy load but does not raise throughput detectably.

The revised E5b study completes 12 training runs and 2,870 evaluation cases.
The validation-selected ES policy learns when to wait while retaining greedy's
robot choice. It reduces small-map backlog by 16.5% near capacity and 15.1% at
heavy load. The prespecified Holm-adjusted gate gives **2 wins, 7 ties and no
losses** across nine map/load cells, below the five-win “most cases” target.
A tie means no detected difference. Gains over the informed hand rule remain
descriptive; no warehouse cell passes the gate. See the
[E5b methods and reproduction record](docs/m2_e5b_experiments.md).

Every figure is redrawn from frozen CSVs, and every number in the paper is
checked against its source file:

```bash
uv run python paper/figures.py          # redraw the result figures
uv run python paper/check_numbers.py    # check every quoted number
python3 paper/build.py --tex-bin /path/to/texlive/bin/<platform>
```

The build needs PDFLaTeX and BibTeX from TeX Live (see
[`paper/README.md`](paper/README.md)); it writes `paper/build/main.pdf`.

The [complete figure and table index](paper/README.md#figure-and-table-sources)
maps every numbered item to its source data and generator/checker.

The report commands rebuild each source file from the archived manifests and
CSVs without running simulations:

```bash
# M1 (E1-E3)
uv run python -c 'from pathlib import Path; from mapf_warehouse.experiments.m1_report import summarize_m1; summarize_m1(Path("results/paper/m1/drop04-heldout"), plots=True)'
# M2 (E4-E5)
uv run python -m mapf_warehouse.experiments m2 --stage report --training-output results/paper/m2/train-v1 --evaluation-output results/paper/m2/e5-v1
# Revised M2 (E5b) and independent evidence checks
uv run python -m mapf_warehouse.experiments.m2_e5b --report
uv run python scripts/audit_e5b.py
uv run python scripts/check_e5b_reproduction.py
# M3 (E6-E8)
uv run python -m mapf_warehouse.experiments m3 --stage report --output results/paper/m3/heldout-v1
# E9 primary and focused studies
uv run python -m mapf_warehouse.experiments e9 --stage report --output results/paper/e9/primary-v1
uv run python -m mapf_warehouse.experiments e9 --stage report --kind secondary --output results/paper/e9/secondary-v1
```

The commands that ran each study from scratch, with seeds and budgets, are in
the methods records: [M1](docs/m1_experiments.md), [M2](docs/m2_experiments.md),
[revised assignment E5b](docs/m2_e5b_experiments.md),
[M3](docs/m3_experiments.md) and [E9](docs/system_experiments.md). The drop
acceptance records in [`docs/`](docs/completion_plan.md) give every outcome,
failure and runtime.

## Current evidence and limits

The module and end-to-end bullets describe evidence from before the drops;
they are kept for traceability, and the paper supersedes them. The drop
bullets record each completed stage.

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
  limits and verification. The final bounded performance study is complete
  in Drop 6 below.
- **Drop 3 harness:** shared metrics, timeouts, resumable manifests, paired
  statistics and plotting are verified. See the [harness guide](docs/experiment_harness.md)
  and [acceptance record](docs/drop03_acceptance.md). The 24-case timing pilot
  is saved; the final 120-case held-out system study is complete in Drop 7 below.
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
- **Drops 8–9 paper:** originally produced a 12-page AAAI-27 draft in [`paper/`](paper/README.md)
  with methods, all study results, a discussion, limitations and conclusion.
  Contribution statements were confirmed on December 15; see the
  [Drop 9 record](docs/drop09_acceptance.md).
- **Drop 10 release check:** a fresh clone passes `uv sync --frozen`, the
  tests, every smoke run and byte-identical report and figure rebuilds; an
  automatic check ties every number in the paper to its source file. See the
  [Drop 10 record](docs/drop10_acceptance.md).
- **Drop 11 poster:** a 12-slide deck for the class poster session, printed as
  a grid of 3 rows and 4 columns. Every number on it comes from the paper. See
  [`poster/`](poster/README.md).

- **Drops 14–18 revision:** revised learners, measured diagnostics and pilots,
  the full E5b evaluation, expanded methods and figures, and an audited paper.
  [Drop 15](docs/handoff/drop-15_codex.md) and
  [Drop 18](docs/handoff/drop-18_codex.md) record the final evidence and checks.

## Viva preparation

The [expanded viva guide](docs/viva/README.md) covers all three modules and the
integrated system, with 127 practice questions, worked examples, paper-figure
explanations and a team mock viva. Open `docs/viva/index.html` in a browser from
a full checkout to use its search, interactive examples and print controls.

The [presentation plan](docs/presentation_plan.md) gives a 15-minute rehearsal
version, a 10-minute class version and Q&A preparation. The
[integrated demo runbook](docs/presentation_demo.md) runs the actual M1/M2/M3
stack and saves an offline replay. The current remaining-work checklist is
at the top of the [completion plan](docs/completion_plan.md).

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

The full test suite passes (493 tests) and `ruff check .` reports no
findings across the repository.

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

To check a release from scratch, the fresh-clone script clones a committed
revision into a temporary directory and runs `uv sync --frozen`, the tests,
Ruff, every smoke run, every report rebuild above, the paper figures and the
number check. Rebuilt files must match the committed bytes (report PDFs may
differ only in their timestamp). It never writes to your checkout.

```bash
scripts/fresh_clone_check.sh --tex-bin /path/to/texlive/bin/<platform>
```

Each experiment also has a seconds-long smoke run:

```bash
uv run python -m mapf_warehouse.experiments system --smoke
uv run python -m mapf_warehouse.experiments assignment --smoke
uv run python -m mapf_warehouse.experiments routing --smoke
uv run python -m mapf_warehouse.experiments sensing --smoke
uv run python -m mapf_warehouse.experiments m1 --smoke
uv run python -m mapf_warehouse.experiments m2 --smoke
uv run python -m mapf_warehouse.experiments m3 --smoke --plot
uv run python -m mapf_warehouse.experiments e9 --smoke
```

These create fresh directories under `results/paper/` unless `--output` names
another location. See the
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

## AI assistance

This project used Claude (Anthropic) and ChatGPT/Codex (OpenAI) as AI
assistants. Claude-assisted work is credited in the existing commit history;
ChatGPT/Codex also assisted with submission-readiness review and documentation.
The student team is responsible for the submitted work and for explaining and
verifying its implementation, results, and individual contributions.
