# M3-D2 — Rolling-horizon planning interface

## Objective

Expose the WHCA* planning window as a caller-facing operation. Each call plans
up to `w` steps from the supplied robot positions and goals, checks the whole
window for vertex and edge-swap conflicts, and returns the first `h` steps as
the prefix to execute. The caller replans from observed positions after those
steps, or immediately when a goal changes.

## Interface

`plan_whca_window(warehouse, agents, window_size=w, commit_steps=h)` returns a
`RollingHorizonPlan` or `None` when no conflict-free window is found. Select
`planner="whca_star"` (default) for prioritized window search or
`planner="ecbs"` for bounded-suboptimal ECBS. Each
agent's `window_paths` entry contains the initial position plus up to `w`
moves. `committed_paths` contains the initial position plus exactly `h` moves.
An agent that reaches its goal early holds there for the rest of the planned
window. Starts and goals must be distinct across agents.

Example control loop:

```python
plan = plan_whca_window(warehouse, current_agents, window_size=w, commit_steps=h)
if plan is None:
    handle_no_window()
else:
    execute(plan.committed_paths)
    current_agents = agents_from_observed_positions_and_latest_goals()
    # Call again after h moves, or immediately after receiving a goal update.
```

Only the committed prefixes are guaranteed conflict-free when concatenated at
the observed shared boundary. The unexecuted suffix is a forecast and must not
be treated as a reservation beyond the next call. The window search uses exact
static-grid distance-to-goal values from breadth-first search, so obstacles and
disconnected cells are represented in the heuristic.

The existing `whca_star` complete-trip API delegates each full window to this
interface with `h = w` and the default planner. Its cyclic priority rotation,
complete-trip behavior, and CBS fallback remain available for compatibility.
The ECBS backend currently calls the existing full-trip bounded-suboptimal
ECBS solver on every rolling call, then projects its conflict-free paths onto
the requested window. Thus its search is not cut off at `w`; the returned plan
still has exactly the requested horizon. `ecbs_weight` controls the focal bound
and `ecbs_max_high_level_nodes` can cap search effort. The stateless API does
not itself execute robot actions or receive events; the integration layer
controls the replan timing by calling it again with current state.

## Verification

`tests/test_rolling_horizon.py` checks window and prefix lengths, full-window
conflict freedom, conflict freedom across a committed boundary, replanning from
observed positions with a changed goal, invalid commit lengths, and empty input.

## Scope boundary

Dynamic risk costs and full simulator execution remain later integration work.
