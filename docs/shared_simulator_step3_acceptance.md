# Shared simulator Step 3 — implementation and verification

**Date:** 2026-11-21  
**Scope:** sparse report generation, shared hidden congestion, execution delays/blockage, deterministic streams, and assignment integration.

## Implemented

- `SimulationEnvironment.step(robot_positions)` advances each segment's hidden state once per tick. It emits at most one report per segment from the nearest eligible robot (Manhattan distance at most one from any segment cell; ties by robot ID). Missing eligibility passes `None` to M1, which performs prediction-only filtering. `step(None)` remains dense solely for compatibility with existing standalone M1 experiments; an explicit empty mapping means no robot can report.
- Transition, emission, sensor dropout, task, and movement streams use stable seeds derived from the master seed. Resetting with the same seed replays the state/report/risk sequence. Reporting robot IDs and true states are simulator diagnostics.
- `TaskAssignmentEnvironment(simulation=...)` wires the HMM RiskMap and hidden execution state to the assignment simulator. It advances the simulator once after the assignment/reward phase and before route planning. It accepts `congestion_delay_probability`; entry into a congested target is delayed with that probability, entry into a blocked target is rejected, and exit from a blocked origin is allowed.
- Execution enforces unique final positions and rejects edge swaps. Independent-path conflicts trigger a one-step WHCA* recovery attempt. Unrecoverable deadlocks remain possible and must be counted as capped/stalled runs.
- DQN and tabular-Q training have a configurable positive episode cap (300 steps by default) and expose `last_episode_truncated`; the environment's proposal episode termination rule remains arrivals through the horizon followed by drain.
- Assigning a task to a robot already at its pickup now begins the pickup/delivery route at the correct milestone.

## Verification run

Commands were run in the project `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_simulation.py tests\test_task_assignment.py -p no:cacheprovider
.\.venv\Scripts\ruff.exe check src\mapf_warehouse\simulation\congestion_generator.py src\mapf_warehouse\simulation\environment.py src\mapf_warehouse\simulation\random_seeds.py src\mapf_warehouse\assignment\environment.py src\mapf_warehouse\assignment\q_learning.py src\mapf_warehouse\assignment\dqn.py tests\test_simulation.py tests\test_task_assignment.py
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

- Focused simulation and assignment tests: **57 passed**.
- Scoped Ruff: **passed**.
- Full project regression: **242 passed in 2.14 seconds**.

## Limits carried forward

- The 300-step training cap avoids an infinite training loop but marks partial returns; training analysis must exclude or separately report truncated episodes.
- q is not specified by the proposal; the API default is 0.0 for compatibility. Any robustness or end-to-end run must select q explicitly and store it in result metadata.
- Stable-ID arbitration is deterministic but may bias robot IDs. A narrow corridor can make opposing tasks physically unschedulable; WHCA recovery is attempted, but evaluation caps remain necessary.
- Existing M1 acceptance results used dense synthetic reports. Step 4 must rerun estimation and calibration with sparse robot-proximity reports before making proposal-like sensing claims.
- No proposal-map benchmark or long experiment was run in this step.
