# Drop 2: routing correctness and stall measurement

**Verified:** 2026-11-22
**Branch / starting HEAD:** `submission-drops` / `3a1da4e`
**Status:** implemented and verified; local commit approved 2026-11-23.

## Changes and evidence

| Change | Verification |
|---|---|
| CA* may finish only after every earlier reserved visit to its goal; robots already at their goal can yield and return | All **110 historical D5 cases** now return valid solutions, including the **10 previously invalid solutions**. Cases cover both proposal maps and fleets of 2, 4, 8 and 12. |
| Rolling WHCA* checks future goal occupancy through the end of its window before parking | Focused crossing-goal regression retains the requested priority order and has no conflicts. |
| Shared static BFS distances in CA*, CBS, ECBS and both WHCA* implementations | Obstacle-detour and unreachable-cell tests; CBS also respects future forbidden goal-wait edges. |
| `planner="ecbs"` now searches a finite window; `"ecbs_full_trip"` retains solve-to-goal then truncate | **108 comparisons** against an independent exhaustive joint-state solver on small grids, plus window-only risk queries, cap behavior, and wait-penalty checks. |
| Assignment execution records operational stalls and checks committed vertex and edge-swap collisions separately from prevented attempts | Tests cover threshold crossings, repeated stalls, oscillation/detours, task/goal changes, reset, blocked execution and prevented swaps. |

The full suite has **295 passing tests**, up from 245 at the hygiene checkpoint;
`ruff check .` is clean. The 108 objective comparisons are contained in 18
parameterized tests (six grid/scenario combinations each), not 108 additional
pytest test cases. These empirical checks do not establish general solver
correctness or lifelong performance.

## Finite-window ECBS contract

`ecbs_window(..., window_size=w)` returns exactly `w + 1` positions per robot.
It resolves vertex conflicts at times `0..w` and edge swaps on transitions
`0..w-1`. Robots need not reach their goals within the window and may leave a
goal to let another robot pass. The rolling adapter still requires distinct
goals; assignment resolves duplicate task endpoints with yield waypoints.

For agent i with goal g_i, its objective contribution is:

```text
sum(t=1..w, c_i(x[t-1], x[t], t)) + BFS_distance(x[w], g_i)

c_i(u,v,t) = 0                                  if u = v = g_i
             1 + beta*risk(v,t) + eta*[u = v]    otherwise
```

`beta` is `risk_weight`; `eta` is `risk_wait_penalty`. Both must be finite and
nonnegative. Risk is in `[0,1]`, must stay deterministic for a given cell/time
within a planning call, and is queried only at times `1..w`. Waiting at the
goal is free, including risk and wait penalties. The terminal BFS term has no
forecast risk. The assignment environment supplies the current risk snapshot
and commits **one step** before replanning; other callers may commit `h <= w`.

Low-level A* is exact on this finite time-expanded graph. BFS distance is a
lower bound on remaining transition costs plus the terminal distance, since
each move costs at least one and a free goal wait preserves distance zero.
Each high-level node cost is therefore a lower bound for joint solutions
satisfying its constraints. Conflict branching preserves coverage of feasible
solutions, and high-level focal selection admits costs at most `weight` times
the minimum OPEN cost. This is the basis for the **finite-objective bound**
when a solution is returned. No low-level focal search is implemented.

This bound does not cover the executed mission's sum of costs, service time,
future risk, or deadlock avoidance. A high-level node cap can return `None`
despite a feasible window and is not a wall-clock timeout. The retained
full-trip risk search has a finite time horizon and may exclude a cheaper
arrival later in an arbitrary time-varying risk sequence.

Windowed conflict resolution follows the idea described in
[Li et al., *Lifelong Multi-Agent Path Finding in Large-Scale Warehouses*](https://ojs.aaai.org/index.php/AAAI/article/view/17344).
The finite terminal-distance objective above is an explicit project variant;
it is not an exact reproduction of that paper's multi-goal RHCR system.

## Stall and collision measurements

The configurable `stall_threshold` defaults to **20 steps**. For a busy robot,
progress means reaching its pickup/delivery target or achieving a new smallest
static BFS distance to that target during the current task phase. A task or
target change resets that robot's streak. Idle robots are excluded. A group
stall is active when at least two busy robots reach the threshold; an event
is counted only on entry into that condition.

| `AssignmentStep.info` field | Meaning |
|---|---|
| `stall_event`, `stall_active` | Entry this tick; current group-stall condition |
| `stall_events`, `had_stall` | Cumulative group events; whether any occurred this episode |
| `stalled_robot_count` | Busy robots at or beyond the threshold this tick, including a lone stalled robot |
| `stalled_robot_steps` | Cumulative sum of `stalled_robot_count`; includes each threshold tick, not earlier streak ticks |
| `no_progress_robot_count` | Busy robots with a positive streak this tick |
| `max_no_progress_streak`, `stall_threshold` | Largest streak observed this episode; configured threshold |
| `committed_vertex_collisions`, `committed_edge_swap_collisions` | Actual conflict pairs in the proposed final positions, checked after resolution; any nonzero value raises before movement is committed |
| `execution_conflicts` | Conflicting attempts prevented by the existing movement resolver |

Temporary detours and oscillations do not reset a streak unless they improve
the best distance. Thus a long valid detour can trigger a stall: this is a
diagnostic, not proof of permanent deadlock. Report the threshold, stalls,
planner failures and episode/time caps separately. Successful steps return
zero committed collisions because the execution invariant is checked; this
does not establish that raw planner proposals were conflict-free. These
diagnostics do not alter reward, task completion or policy-visible features.
All counters reset with the episode. Drop 3 will aggregate them consistently.

## Reproduction and provenance

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
# Keep the accepted evidence; use a new output directory for a rerun.
.venv/bin/python examples/validate_drop02_routing.py --output tmp/drop02-rerun
# Preserve the two edited files' existing CRLF line endings during diff checks.
git -c core.whitespace=cr-at-eol diff --check
```

The runner refuses to overwrite an existing output directory. The accepted
[per-case CSV](../results/drop02_routing/ca_regression.csv) and
[summary / hashes](../results/drop02_routing/summary.json) record 110 successes,
zero invalid solutions and zero no-solution results. Scenario selection matches
the historical runner's connected valid rows in source order. Validation
checks agent sets, endpoints, passable cells, legal moves, vertex collisions
and edge swaps. Earlier CSVs are preserved unchanged.

The manifest identifies starting HEAD and explicitly records `source_dirty`
because the user requested a commit prompt after verification. SHA-256 hashes
identify the actual source, runner, validator and inputs used. This is a
correctness regression, not a replacement for final-paper performance runs.
Old M3 numbers describe the previous implementation. Drop 6 must evaluate the
corrected planners with matched configurations and separately named variants.

## Local commit gate and next work

The user approved local commits for the reviewed Drops 1–4 on 2026-11-23.
This routing/execution checkpoint follows the separate Drop 1 supplement.
It includes the execution deadline helper used by the later harness because
the shared environment now imports it. The existing `drop-01` tag is preserved;
no merge, new tag or push is authorized. Commit message:

```text
drop-02: fix reservations, add windowed ECBS and stall diagnostics
```

The original next step was **Drop 3: shared experiment harness and statistics**.
See its [acceptance record](drop03_acceptance.md) for subsequent work. Broader routing
sweeps, timeout enforcement, parameter sensitivity, final research figures
and the submission paper remain work for later drops.
