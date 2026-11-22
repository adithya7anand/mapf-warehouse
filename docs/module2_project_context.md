> **Historical context snapshot (2026-11-01):** This document predates the implemented Module 2 assignment environment, policies, task generator, tests, and saved M2 experiments now present in this repository. Its statements that those files were empty or results were absent are superseded by later milestone reports and `docs/submission_inventory.md`. Current live-simulation and proposal-map integration evidence is in `docs/m2_shared_simulation_step6.md` and `docs/end_to_end_step7.md`. Preserve this snapshot as an earlier audit; do not use its stale M2 status as current fact.

# Module 2 implementation context

**Repository:** `D:\Adi_Boston\proj\mapf-warehouse`  
**Proposal:** `D:\Adi_Boston\proj\CS5100_Project_Proposal_Anand_Bagayatkar_Kim (2).pdf`  
**Audit basis:** source, reports, configuration, and saved artifacts inspected on 2026-11-01. No tests or experiments were run for this audit.

## Project and proposal

The project studies multi-agent pathfinding (MAPF) for warehouse robots on 4-connected MovingAI grids with shelves/obstacles. A shared time-stepped simulator generates pickup/delivery tasks, congestion, robot reports, and robot states. Hidden congestion is intended to remain hidden from operational policy inputs; it is available to score oracle/evaluation conditions. Proposal owners are Adithya Anand (Module 1, probabilistic estimation), Soham Bagayatkar (Module 2, reinforcement-learning assignment), and Minseong Kim (Module 3, heuristic-search routing).

At each step, Module 1 consumes noisy/missing reports and estimates congestion by aisle segment, publishing cell risk. Module 2 selects a robot for a pending task or waits. Module 3 routes robots and executes conflict-free path prefixes; movement and elapsed time affect robot availability, task completion, and future assignment state. The proposal’s architecture therefore couples task queue, robot state, risk estimates, and rolling route execution in one simulator.

The proposal specifies a Poisson task-arrival process with rate `lambda`; pickup/delivery tasks; oldest-first queueing; assignment of the oldest task to one of the `c` nearest idle robots or waiting; and reward `r_t = -(number of unfinished tasks) minus the total time spent in the system`. A shared DQN scores each candidate robot-task pair from global features and candidate features including path distance to pickup, summed path risk, and robot idle time; wait has a separate output. It calls for tabular Q-learning and nearest-robot and risk-aware greedy baselines, Double-DQN targets, replay, and training first on a small map with fast CA* routing. Evaluation is intended to compare these policies under matched seeds/task streams/congestion, then no-risk, HMM-risk, and true-state oracle system conditions on both proposal maps.

**Proposal ambiguities to resolve at M2-D0:** numerical `lambda` and `c`, task destination generation, episode start/termination/horizon and queue initialization, what “total time spent in the system” means in a per-step reward (cumulative sojourn time versus a per-step cost), whether unfinished tasks include in-service tasks, and how assignment delay/service time are credited. Define whether candidate path distance/risk is a pickup-only route or includes delivery. These are not silently determined here.

## Verified repository checkpoint

- Branch: `master`; HEAD: `fff7ce1f42dfefd61099306f81334debbfa8ab27` (`Complete Module 1 and Module 3`, 2026-10-31 21:46:32 +0530).
- At audit start, `git status --porcelain=v2` was empty: no staged, unstaged, or untracked user changes. The earlier staged checkpoint described in chat is now part of this commit.
- Python requirement is `>=3.11`. `pyproject.toml` lists NumPy, pandas, matplotlib, pytest, and Ruff; it does not declare PyTorch, TensorFlow, JAX, or another DQN framework. `uv.lock` likewise has no such ML dependency. No package was installed and the local runtime availability probe could not initialize the uv cache due to access denial at `D:\Cache\uv`; installed ML framework availability remains unverified. Choose a framework only after checking the intended runtime/environment.

## Module 1: probabilistic estimation

**Implemented interfaces.** `src/mapf_warehouse/integration/risk_map.py` provides `RiskMap(warehouse, model=None, cell_to_segment=None)`, `update(position, observation_or_None)`, `probabilities_at(position)`, `risk(position)`, `snapshot()`, and `reset(...)`. The model is an HMM over free/congested/blocked states; risk is `P(CONGESTED)+P(BLOCKED)`. A mapping shares one filter per segment and projects that belief to member cells. `src/mapf_warehouse/integration/controller.py` also exposes `plan_with_risk_map` for single-agent risk-aware A*.

**Learning and baselines.** The accepted M1 handoff documents scaled HMM filtering with missing observations, Baum–Welch learning of transition/emission/initial probabilities, random restarts and emission-based state ordering. Baseline implementations are in `src/mapf_warehouse/probabilistic/baselines.py`: last observation, stationary distribution, and known-parameter filtering. The learned model used by M1-C4/M3-D6 is `results/hmm_segment_learning_m1_c3/learned_model.json`. Related scripts/artifacts: `examples/train_evaluate_hmm_segments_m1_c3.py`, `examples/evaluate_hmm_estimation_robustness_m1_c2.py`, `examples/benchmark_risk_baselines.py`, `examples/evaluate_learned_hmm_routing_m1_c4.py`; `results/hmm_estimation_robustness_m1_c2/`, `results/drop3d_baselines/`, and `results/m1_c4_learned_routing/`.

**Evidence and limits recorded in `docs/module1_handoff.md`.** Synthetic C1 baseline scores and C2 robustness grid are recorded. C3 used 24 training sequences and three restarts; one converged while two reached the iteration cap. C4 compares 30 paired single-agent routes with a static snapshot and the learned model’s own synthetic generator. The handoff records a 177-test regression at that time. It accepts M1 for the synthetic simulator only; it does not establish real-sensor calibration, out-of-distribution reliability, robust convergence, multi-robot traffic effects, or changing risk during a route. M3-D6 later records the project suite at 196 tests; neither count was rerun during this audit. The current simulator generates one observation per segment per step and broadcasts it to cells; it does not implement the proposal’s sparse robot-proximity report process.

## Module 3: routing and risk integration

**Planners/interfaces.** `src/mapf_warehouse/algorithms/` contains prioritized planning/CA*, WHCA*, ECBS, and CBS reference planning. `plan_whca_window(...)` in `whca_star.py` selects `planner="whca_star"` or `"ecbs"`, plans a window of `window_size`, returns `RollingHorizonPlan` with full and committed paths, and expects replanning after committed moves or a new goal. Risk is a callback `(position, timestep)` with entering-cell cost `1 + risk_weight * risk`; CBS is a small-instance reference. In the ECBS branch, the current implementation solves full trips and projects those routes into a window, rather than independently optimizing a bounded window.

`plan_rolling_window_with_risk_map(...)` in `src/mapf_warehouse/integration/controller.py` consumes M1’s `RiskMap.risk(position)` as a constant-per-call risk callback, requires the same warehouse object and complete traversable-cell mapping, and accepts `risk_weight=0` for no-risk planning. Callers update beliefs, invoke the planner, execute only committed paths, then update/replan. Oracle-risk conditions are built in evaluation runners and are not an operational RiskMap input.

**Proposal-map evidence.** M3-D5 documents a deterministic longest straight-run segment mapping (horizontal tie break) with full traversable-cell coverage: map `warehouse-10-20-10-2-1` has 5,699 traversable cells/1,201 segments; `...-2-2` has 9,776/1,402. Mappings are under `results/m3_d5_proposal_maps/segment_mappings/`. The D5 report and CSVs in `results/m3_d5_proposal_maps/` include bounded fleet and scenario comparisons, CBS references on small cases, matched HMM/oracle/no-risk cases, and risk-weight sweeps. D6 acceptance output is `results/m3_d6_integration/rolling_riskmap_acceptance.csv`.

`docs/m3_d6_integration_acceptance.md` records four successful ECBS rolling windows (one two-agent instance per map, no-risk and HMM-risk), 8 focused integration tests, 196 full-suite tests, and scoped Ruff passing at that time. This is a bounded interface/window acceptance, not complete mission, deployment, or real-data acceptance. D5 reports 71/90 successes in one matched sample and failures for risk-aware rolling WHCA* at higher risk weights; another sensitivity sample failed WHCA* for beta >=3. ECBS can be slow; risk is static within each planning call. Results are descriptive samples, not general statistical claims. Tests were not rerun in this audit.

## Module 2 starting point

The following Module 2 files exist but are **0 bytes** at inspection:

- `src/mapf_warehouse/assignment/__init__.py`, `baselines.py`, `double_dqn.py`, `dqn.py`, `q_learning.py`, `state.py`
- `src/mapf_warehouse/simulation/task_generator.py`
- `examples/run_assignment_demo.py`
- `tests/test_task_assignment.py`

No Module 2 assignment/task implementation was present in those files. `results/assignment_experiments/` exists, but no specific contents are asserted here; the repository search found no saved results with assignment/task/DQN/Q-learning names. Existing simulation, agent, map, planner, and integration code is implemented and must be examined before defining adapters; the above placeholders are not proof that every assignment-related capability is absent elsewhere.

**Dependency/runtime constraint:** DQN/Double DQN has no declared ML framework dependency in project configuration or lockfile. Current config supports Python 3.11+, NumPy, and the existing uv-managed test/lint tools. Do not add dependencies until the available execution environment and project dependency policy are established. A NumPy-only implementation or a documented chosen framework may be considered at implementation time.

**Training/evaluation requirements from the proposal:** nearest-idle greedy and risk-aware greedy baselines; small-map tabular Q-learning; DQN candidate scoring with shared global/candidate features and a separate wait action; replay, target network, exploration schedule, action masking, checkpointing, and Double-DQN targets; same task streams/seeds/congestion across policies; sweep load and congestion; record learning curves, completion/throughput, service time, assignment delay, travel/planning time, reward, deadlocks, runtime, failures, and uncertainty. Proposal-map evaluation uses `warehouse-10-20-10-2-1` (161x63) and `warehouse-10-20-10-2-2` (170x84); a generated small map is proposed for fast RL training. The reported task input includes `lambda`, but no concrete value is specified.

## Integration contract and guardrails

1. Treat Module 1’s posterior risk (`RiskMap.risk`) as the operational risk input. Do not pass hidden congestion states, generator internals, or oracle risk to policy observations, features, replay, exploration, or action selection. Restrict true state to scoring/evaluation and explicitly labeled oracle runs.
2. Use Module 3 interfaces for comparable route distance and risk features, and for executing assigned robots. Coordinate cost convention: risk-aware planners charge each entered cell `1 + beta*rho`; candidate route-risk feature should have a defined aggregation that matches the planned path and is not confused with planner cost. The proposal specifically names summed risk along the path.
3. Keep the current `RiskMap` and routing APIs stable. Module 2 should call the M1/M3 public interfaces rather than duplicating HMM or planner internals. RiskMap beliefs update from reports; its projected risk is static over a planning call, so long-running tasks need an agreed refresh/replanning policy.
4. Shared integration surfaces likely to overlap include `src/mapf_warehouse/simulation/environment.py`, `models/agent.py`, `integration/controller.py`, package `__init__.py` files, and shared tests. Inspect the current versions before editing, preserve existing M1/M3 user changes, and keep full regression coverage. The current committed checkpoint has no user-local changes, but later implementation work must recheck status before touching files.

## Reproduction and validation commands

Run from `D:\Adi_Boston\proj\mapf-warehouse` in the configured uv environment. These are repository-recorded commands, not commands executed in this context audit:

```powershell
uv run pytest -q -p no:cacheprovider
uv run ruff check src/mapf_warehouse/integration tests/test_integration.py examples/accept_m3_d6_integration.py
uv run python examples/accept_m3_d6_integration.py
```

The first is the recorded full suite. The second is the scoped M3-D6 Ruff command; M1 handoff also records scoped Ruff on M1-touched files, but no single project-wide lint gate is claimed (the M1 handoff notes repository-wide Ruff diagnostics in legacy/experiment files). The acceptance runner regenerates its output, so preserve/inspect existing result files before running it. Module-specific reproduction commands and historical metrics are recorded in `docs/module1_handoff.md`, `docs/m3_d5_proposal_map_benchmark.md`, and `docs/m3_d6_integration_acceptance.md`.

## Discrepancies and unresolved items

- Historical test counts differ by checkpoint: M1 handoff says 177, M3-D5 says 187 in one run, and M3-D6 records 196. These are dated recorded results, not current verification; no tests were run for this note.
- Proposal sparse robot-proximity reports differ from the simulator’s documented full per-segment broadcast observations.
- Module 3 acceptance covers selected bounded routing cases/windows; known WHCA* failures at higher risk weights and ECBS runtime limits should inform M2’s training/evaluation scope.
- Assignment reward and episode semantics, `lambda`, `c`, and exact feature/path definitions need to be made explicit before experiments.
- The uv environment probe could not access its configured cache, so installed framework availability is unknown; project metadata/lockfile include no DQN framework.
