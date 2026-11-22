# M2-D1 — Task and assignment environment

**Status:** complete for the scoped assignment MDP.  
**Baseline:** M2-D0 passed with 196 tests and scoped M1/M3 integration lint. The user approved the proposed backlog/sojourn reward and arrival/drain episode convention by directing us to proceed.

## Implementation

- `src/mapf_warehouse/simulation/task_generator.py` adds `PoissonTaskGenerator` and immutable `PickupDeliveryTask`. A seeded NumPy generator samples Poisson batches. Pickup and delivery are distinct traversable cells in one connected component, selected uniformly over valid ordered pairs; task IDs and replay after reset are deterministic for a seed.
- `src/mapf_warehouse/assignment/environment.py` adds `TaskAssignmentEnvironment`. It initializes idle robots, generates arrivals after the current decision and movement tick, exposes the FIFO queue, and assigns only the oldest task. Busy robots cannot be selected. Up to `candidate_count` nearest idle robots are listed, sorted by shortest-path distance and stable robot ID; `WaitAction` is always valid.
- Assignment advances each robot one cell per tick along deterministic shortest paths through pickup and delivery. Arrivals stop at the configured horizon; the environment drains queued and active work until all tasks complete. Reward is negative unfinished count each transition, plus one negative sojourn-time charge on completion.
- `assignment/state.py` defines typed wait/assign actions, policy-visible observations, robot snapshots, and candidate features. Global features expose time, queue/workload, idle/busy counts, mean queue age, and mean supplied risk. Candidate features include shortest pickup distance, the sum of estimated risk on entered path cells, and idle time. True congestion is not read by the assignment environment.
- `assignment/__init__.py` and `simulation/__init__.py` export the new public types. No M1/M3 source interfaces were modified.

## Scope and limitations

The default `risk_at` is zero; callers can provide an estimated-risk accessor such as `RiskMap.risk`. The environment uses shortest-path distance and an abstract one-cell-per-tick execution model. It does not yet model congestion delays, multi-robot vertex/edge conflicts, rolling replanning, sparse robot-proximity reports, or M1/M3 end-to-end integration; those belong to later integration/evaluation work. `arrival_rate`, `candidate_count`, robot starts, and arrival horizon are required configuration inputs because the proposal supplies no numeric values.

## Verification

- Focused tests: `uv run --offline --no-sync pytest -q -p no:cacheprovider tests/test_task_assignment.py --basetemp C:\Users\admin\Documents\Codex\m2d0-pytest-tmp` — **12 passed**.
- Scoped Ruff: `uv run --offline --no-sync ruff check src/mapf_warehouse/assignment src/mapf_warehouse/simulation tests/test_task_assignment.py` — **passed** (using a writable `RUFF_CACHE_DIR`).
- Full regression after implementation: `uv run --offline --no-sync pytest -q -p no:cacheprovider --basetemp C:\Users\admin\Documents\Codex\m2d0-pytest-tmp` — **208 passed**.

The `--offline --no-sync` flags and writable pytest/Ruff/uv cache paths were needed because the configured machine cache/temp locations denied access. No packages were installed. No experiments, staging, or commits were performed.
