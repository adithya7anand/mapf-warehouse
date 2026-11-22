# M3-D4 — Time-varying risk costs

## Cost model

Both rolling-window backends accept `risk_at(position, timestep)` and
`risk_weight=beta`. The starting cell is excluded. Entering a cell at timestep
`t` costs:

```text
1 + beta * risk_at(position, t)
```

Risk values must be probabilities in `[0, 1]`, and `beta` must be
non-negative. A positive `beta` requires a callback. The callback is evaluated
when the planner enters a cell, including a wait in the same cell, so a
time-varying hazard can change whether the planner waits, detours, or continues
directly. Set `risk_weight=0` to retain distance-only planning.

For WHCA*, risk-aware time-expanded A* minimizes accumulated movement and risk
cost, with exact static distance as an admissible lower bound. For ECBS, the
low-level constrained A* uses the same time-indexed cost and the high-level
focal search compares the resulting total risk-weighted path costs. ECBS still
searches complete routes to goals on each rolling call; its output is projected
onto the requested window as documented in M3-D3.

Timesteps are relative to the supplied current positions: the first move is
evaluated at `t=1`. On replanning, the caller supplies a new risk snapshot or a
callback representing the updated forecast, and time starts again at one.
This keeps the callback stateless and makes snapshot timing the integration
layer's responsibility.

## Example

```python
plan = plan_whca_window(
    warehouse,
    current_agents,
    window_size=8,
    commit_steps=3,
    planner="ecbs",
    risk_at=lambda position, timestep: forecast[position][timestep],
    risk_weight=5.0,
)
```

## Verification

The rolling-window tests confirm that a cell with elevated risk at one
particular timestep changes the route for both WHCA* and ECBS, while each
returned window remains conflict-free. They also check invalid probability
values and preserve the no-risk tests. Focused regression passed: **38 tests**.
The full project regression passed: **187 tests** (`python -m pytest -q
-p no:cacheprovider`). Ruff passed on the changed source and test files.
