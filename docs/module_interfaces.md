# Module interfaces and shared-state rules

Coordinates are `(row, column)` tuples. `Warehouse.is_valid(position)` defines
passable cells. The module boundaries below are public integration points in
the current source.

## M1 — risk estimation

- `RiskMap(warehouse, model, cell_to_segment)` holds one posterior per mapped
  aisle segment and projects its non-free probability to cells.
- `RiskMap.update(position, observation)` consumes an observation label or
  `None`; a missing report advances the state model without an emission update.
- `RiskMap.risk(position)` returns the current scalar risk in `[0, 1]`.
- `load_hmm_model(path)` reads the saved learned model. Proposal-map segment
  mappings are in `results/m3_d5_proposal_maps/segment_mappings/`.

## M2 — assignment

- `TaskAssignmentEnvironment(warehouse, robot_starts, arrival_rate,
  arrival_horizon, candidate_count, ...)` owns the FIFO queue, robot/task
  lifecycle, task stream, and reward.
- `decision_context()` returns an `AssignmentObservation`, candidate features,
  and currently valid actions. It does not expose hidden-state labels.
- `AssignAction(robot_id)` assigns the oldest task. `WaitAction()` is always a
  valid alternative. Busy robots are excluded from assignment candidates.
- `AssignmentPolicy.select_action(context, explore=False)` is shared by greedy,
  tabular Q, DQN, and Double-DQN implementations.
- Reward per transition is exactly
  `-float(number of unfinished tasks after the assignment decision and before
  movement)`. Sojourn and assignment delay are returned for measurement, not
  added a second time to reward.

## M3 — routing and execution

- `plan_whca_window(warehouse, agents, window_size, commit_steps, ...)` returns
  a conflict-free rolling window or `None`. `plan_rolling_window_with_risk_map`
  adapts a segment `RiskMap` to its cell/time risk callback.
- Set `rolling_planner="whca_star"` or `"ecbs"` on the assignment environment
  to route multiple robots. `planning_risk_at` is separate from `risk_at` so an
  oracle route-cost condition cannot silently enter assignment features.
- The environment applies true hidden blockage/delay only while executing
  movement. `execution_conflicts` counts attempted conflicts resolved before
  committing positions; duplicate final positions raise an error.
- When task goals collide, active tasks receive priority and the planner uses
  temporary yield waypoints for duplicate goals or occupied active targets.

## Simulator input boundary

`SimulationEnvironment` advances hidden congestion once per segment per tick
and reports only segments in or adjacent to robot positions. `missing_probability`
applies to eligible reports; ineligible segments are not counted as missing
sensor readings. The execution layer may call `hidden_state_at` for movement
effects and for explicitly labeled oracle planner comparisons. Do not pass
these labels into policy observations, candidate features, exploration, or
replay.

The regression tests for these contracts are in `tests/test_task_assignment.py`
and the integration tests under `tests/test_integration.py`.
