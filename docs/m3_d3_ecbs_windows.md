# M3-D3 — ECBS in rolling windows

## Implementation

`plan_whca_window` now supports `planner="ecbs"`. Each invocation runs the
existing ECBS solver from the supplied current positions and goals, then
projects those conflict-free full-trip paths onto a `w`-step window. The caller
executes only the first `h` steps and replans from observed positions, so ECBS
is run again after each commit interval or goal update. Goal occupancy is
extended through the end of the visible window when a robot arrives early.

`ecbs_weight` sets the high-level focal bound. An optional
`ecbs_max_high_level_nodes` bounds high-level search effort; when ECBS reaches
that cap and returns no solution, the window API returns `None`.

## Important scope detail

The current ECBS implementation searches complete paths to goals. Its internal
search is not time-limited to `w`; `w` limits the returned/projected window.
The output is checked for vertex and edge-swap conflicts after projection.
This makes the existing ECBS implementation usable with the rolling online
interface while preserving its bounded-suboptimal full-trip semantics. A
future true finite-horizon ECBS variant would need partial-goal boundary states
and a revised low-level search.

## Verification

`tests/test_rolling_horizon.py` exercises the ECBS backend, requested window
and commit lengths, conflict freedom, and invalid backend selection. Focused
regression passed: **18 tests** across rolling-window, WHCA*, and ECBS suites.
The full project regression passed: **184 tests** (`python -m pytest -q
-p no:cacheprovider`). Ruff passed on the changed source and test files.
