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
  to route multiple robots. Since Drop 2, `"ecbs"` resolves conflicts only in
  the window using transition costs plus a terminal BFS distance; low-level
  search is exact and focal selection is high-level only. `"ecbs_full_trip"`
  retains solve-to-goal then truncate. See the [objective and limits](drop02_acceptance.md).
- `planning_risk_at` is separate from `risk_at` so an oracle route-cost condition
  cannot silently enter assignment features. The environment supplies a risk
  snapshot and defaults to one move before replanning. Drop 3 adds
  `rolling_commit_steps` and `ecbs_weight`; cached moves are discarded on goal
  changes or execution deviations. `planner_called` identifies actual solves.
  Windowed ECBS
  honors `planning_risk_wait_penalty`; the full-trip variant rejects a nonzero
  wait penalty. The rolling adapter returns `w+1` positions and `h+1` committed
  positions, including the start.
- The environment applies true hidden blockage/delay only while executing
  movement. `execution_conflicts` counts attempted conflicts resolved before
  committing positions. Both final vertex and edge-swap conflicts raise an
  error before movement is committed. Valid steps report zero in
  `committed_vertex_collisions` and `committed_edge_swap_collisions`.
- When task goals collide, active tasks receive priority and the planner uses
  temporary yield waypoints for duplicate goals or occupied active targets.
- `stall_threshold=20` configures the no-progress diagnostic. `AssignmentStep.info`
  exposes per-tick group-stall flags and stalled-robot count, plus cumulative
  event/robot-step counters and maximum streak. Progress requires a new best
  BFS distance to the current task target. A long valid detour may trigger it;
  it is not a proof of deadlock. Counters reset with the episode and do not
  affect reward or policy observations. Field definitions are in the
  [Drop 2 acceptance record](drop02_acceptance.md).

## Experiment integration

`mapf_warehouse.experiments.run_episode(EpisodeConfig(...))` evaluates a frozen
policy with exploration disabled and returns metrics, task lifecycles and tick
records. The [harness guide](experiment_harness.md) defines fixed measurement
denominators, oracle interventions, timeouts and seed pairing. Per-call routing
deadlines are optional in the assignment environment and configured explicitly
by the experiment harness. The CLI adds provenance, incremental output and resume.

## Simulator input boundary

`SimulationEnvironment` advances hidden congestion once per segment per tick
and reports only segments in or adjacent to robot positions. `missing_probability`
applies to eligible reports; ineligible segments are not counted as missing
sensor readings. The execution layer may call `hidden_state_at` for movement
effects and for the explicitly labeled oracle conditions: `oracle_planner`
passes the true state to the planner cost only, and `oracle_system` (the E9
oracle) also passes it to the assignment policy's risk features. Outside
these conditions, do not pass these labels into policy observations,
candidate features, exploration, or replay.

The regression tests for these contracts are in `tests/test_task_assignment.py`,
`tests/test_drop2_routing.py`, `tests/test_stall_metrics.py`, and the integration
tests under `tests/test_integration.py`.
