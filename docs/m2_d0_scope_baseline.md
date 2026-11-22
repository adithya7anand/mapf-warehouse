> **Historical baseline (2026-11-01):** At this point Module 2 files were empty. The assignment environment, policies, tests, and later M2 experiments were implemented afterward. Use `docs/submission_inventory.md` and `docs/m2_shared_simulation_step6.md` for current status; the original baseline facts below are retained as a dated record.

# M2-D0 — Scope and baseline audit

**Date:** 2026-11-01  
**Repository:** `D:\Adi_Boston\proj\mapf-warehouse`  
**Proposal:** `D:\Adi_Boston\proj\CS5100_Project_Proposal_Anand_Bagayatkar_Kim (2).pdf`

## Baseline checkpoint

- Branch `master`, HEAD `fff7ce1f42dfefd61099306f81334debbfa8ab27` (`Complete Module 1 and Module 3`).
- Existing work at start: only untracked `docs/module2_project_context.md`; preserved. No staged or modified tracked files.
- Environment: project `.venv`, CPython 3.11.15, NumPy/pytest/Ruff importable. PyTorch, TensorFlow, and JAX are not importable and are not declared in `pyproject.toml` or `uv.lock`.
- Baseline full regression: **196 passed** using `uv run --offline --no-sync pytest -q -p no:cacheprovider --basetemp C:\Users\admin\Documents\Codex\m2d0-pytest-tmp`. The configured default uv cache and pytest temp locations were inaccessible, so the run used writable task-specific locations; no dependencies were installed.
- Scoped M1/M3 integration lint: **passed**, `uv run --offline --no-sync ruff check src/mapf_warehouse/integration tests/test_integration.py examples/accept_m3_d6_integration.py`.
- Module 2 files remain zero bytes: `assignment/{__init__,baselines,double_dqn,dqn,q_learning,state}.py`, `simulation/task_generator.py`, `examples/run_assignment_demo.py`, and `tests/test_task_assignment.py`.

## Current interfaces relevant to M2

- M1 operational estimate: `RiskMap.risk(position)` returns `P(CONGESTED)+P(BLOCKED)`. `update(position, observation_or_None)` consumes available reports. The current simulator broadcasts one report per segment each step; sparse robot-proximity reporting from the proposal is not implemented.
- M3 path interface: `plan_rolling_window_with_risk_map(...)` consumes the estimated RiskMap, returns rolling conflict-free path prefixes, and can use `risk_weight=0` for a no-risk condition. `plan_whca_window(...)` supports WHCA* or ECBS. The risk estimate is static within a planning call.
- Candidate path features must use public map/planner interfaces. Hidden generator state and oracle risk must not enter policy state, action selection, or training transitions; true states may be retained in evaluation-only records.

## Agreed MDP contract

The proposal does not fully define an executable MDP. The user approved proceeding with the reward and episode conventions below. Remaining experiment settings are explicit environment parameters rather than hidden defaults.

**Decision epochs and state.** Use one simulator tick as one MDP step. The observable state contains the pending FIFO task queue (task IDs, pickup/delivery cells, arrival tick, age), each robot’s current cell and idle/busy status (assigned task and remaining route/execution state), current tick/episode phase, and M1 estimated cell risk or the features derived from it. True congestion is excluded. Task ages and active service state are observable bookkeeping, not hidden environment state.

**Actions.** At a tick with a nonempty queue, expose the oldest pending task and a sorted candidate set of up to `c` nearest idle robots. Actions are `assign(task, robot)` for candidates or `wait`. Distance ties use stable robot ID ordering. If there are no idle robots, only `wait` is valid. A selected task is removed from the queue exactly once and its selected robot becomes busy; busy robots cannot receive another task. Later pending tasks are not assigned ahead of the oldest. If multiple tasks arrive in one tick, they enter FIFO order using a stable task ID tie break.

**Transition.** Generate `K_t ~ Poisson(lambda)` task arrivals per tick. Sample a connected component proportional to its number of ordered distinct cell pairs, then sample a distinct pickup/delivery pair uniformly from it. At each tick: apply the assignment/wait action to the current queue; advance busy robots one route cell; increment time and complete tasks that reached delivery; then, if the new tick is within the arrival horizon, generate arrivals tagged with that tick. Arrivals are available at the next decision. M2-D1 uses deterministic shortest paths as an abstract movement-duration model; conflict-free multi-agent execution is deferred to M2-D5. In the full system, congestion is hidden simulator state and affects movement; policy receives only reports processed by M1 and its posterior RiskMap. Seed all stochastic streams independently and record their seeds.

**Candidate features.** Global features summarize tick/episode phase, queue length and ages, free/busy robot counts, and estimated congestion summary. Per-candidate features include pickup path distance, sum of estimated cell risk along the chosen path to pickup, and idle time (plus any documented task/robot status features). The M3 path/risk cost convention is `1 + beta*rho` per entered cell; the proposal’s “summed risk” should be retained as a separate feature `sum(rho)` and must not be confused with full path cost. The proposal does not say whether delivery-leg distance/risk also belongs in candidate features; the current proposal is pickup leg only.

**Reward (revised).** Per transition, apply `-N_unfinished` after the assignment action and before movement. Unfinished tasks include both queued and assigned/in-service tasks. A task arriving at the end of a tick first incurs cost on the next transition; a task completing on a transition incurs its final unit cost on that transition. Thus a task's accumulated cost equals its arrival-to-completion sojourn duration. There is no separate completion-time lump-sum penalty.

**Episode.** Start with an empty queue and all robots idle at configured starts; accept arrivals through `arrival_horizon`; stop arrivals and continue until all arrived tasks complete. M2-D1 does not impose an arbitrary drain cutoff. Report both arrival horizon and actual drain length. The proposal does not specify a fixed-length truncation rule.

**Unspecified configuration values.** `lambda`, candidate count `c`, fleet size/map for the training smoke run, arrival horizon, task endpoint sampling policy, safety cap, and time-tick semantics have no final values in the proposal. Treat them as explicit config parameters and seed every random stream; do not invent proposal values in code or claim a benchmark result until selected.

## D0 gate

**Baseline reproducibility: pass** for this environment with the explicit temp/cache overrides above. **Scope audit: pass. MDP agreement: pass** after the user replied “let’s proceed” to the proposed reward and episode conventions. The arrival/action ordering and task endpoint sampling are now explicit. Numeric `lambda`, `c`, map/fleet, and arrival horizon remain configuration inputs and must be recorded for each experiment. M2-D0 made no source-code, task-file, test-file, experiment-output, staging, or commit changes.

**M2-D0 status: complete.**
