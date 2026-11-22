# Step 5 — M3 execution under hidden congestion

**Status:** Bounded proposal-map execution sweep complete; broader sensitivity coverage remains a limitation.

## Reproduction

```powershell
.\.venv\Scripts\python.exe examples\evaluate_m3_congested_execution.py `
  --scenario-sets 1 --agents 2 `
  --delay-probability 0.2 --missing-probability 0.1 `
  --risk-weights 0 5 --window-sizes 8 16 `
  --max-steps 500 --ecbs-max-high-level-nodes 25 `
  --output-dir results\m3_congested_execution
```

The run used the original proposal maps, their validated M3-D5 segment
mappings, the existing M1 C3 model, two agents, and the first valid two-agent
instance from scenario set 1 on each map. At every tick, M1 received only
reports from nearby robots; the hidden segment HMM advanced once per tick.
Movement into a `BLOCKED` destination was rejected. Entry into a `CONGESTED`
destination was delayed with probability `q=0.2`. The q value is an explicit
experiment assumption because the proposal gives no numeric value. The same
seed, scenario starts, hidden-state generator, and movement stream were used
across planner conditions on each map.

The conditions were prioritized CA* (independent path planning), rolling
WHCA*, and rolling ECBS. WHCA* swept risk weight `beta={0,5}` and windows
`w={8,16}`. ECBS was evaluated at `beta=0`, `w={8,16}`. Risk-weighted ECBS was
attempted but took more than five minutes on its first map-1 case before
producing a row; it was excluded from the bounded final grid. CBS remains the
small-instance reference in the prior M3-D5 benchmark, but was not re-run under
congestion here.

## Results

All 14 completed cases reached every goal within the 500-tick cap. There were
zero planning failures, execution conflicts, position-invariant violations,
or capped routes. Each row records movement delays, blocked attempts, runtime,
and the longest no-motion streak in
`results/m3_congested_execution/per_case.csv`; `summary.csv` groups the
completed cases.

| Map | Planner | beta | Window | Ticks | Delays | Blocked attempts | Runtime (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Map 1 | Prioritized CA* | 0 | — | 255 | 26 | 67 | 5.40 |
| Map 1 | WHCA* | 0 | 8 / 16 | 255 / 255 | 26 / 26 | 68 / 68 | 8.88 / 11.25 |
| Map 1 | WHCA* | 5 | 8 / 16 | 284 / 319 | 12 / 11 | 39 / 27 | 10.87 / 16.67 |
| Map 1 | ECBS | 0 | 8 / 16 | 255 / 255 | 26 / 26 | 67 / 67 | 9.27 / 9.15 |
| Map 2 | Prioritized CA* | 0 | — | 85 | 8 | 26 | 2.38 |
| Map 2 | WHCA* | 0 | 8 / 16 | 85 / 85 | 8 / 8 | 26 / 26 | 5.22 / 6.47 |
| Map 2 | WHCA* | 5 | 8 / 16 | 287 / 171 | 12 / 9 | 49 / 49 | 18.83 / 16.79 |
| Map 2 | ECBS | 0 | 8 / 16 | 85 / 85 | 8 / 8 | 26 / 26 | 4.52 / 4.59 |

Risk-weighted WHCA* changed completion times in opposite directions across the
two windows and maps. This one-instance-per-map sample does not establish a
general risk-planning benefit. High blocked-attempt counts reflect repeated
tries against segments while their synthetic hidden state remains `BLOCKED`;
they are attempts, not distinct cells. Sparse reports reached only about
0.3% of segment-ticks with two moving agents in these routes.

## Validation and limits

The runner validates each proposal-map segment mapping before execution and
checks that movement resolution leaves unique robot positions. The full
regression after this work passed **242 tests**; scoped Ruff passed for the
runner and modified assignment environment. Existing tests cover blocked
entry, congestion delay, edge swaps, and vertex conflicts.

This is a small execution benchmark, not a broad proposal hypothesis test: it
uses two agents, one scenario instance per map, one q value, and the existing
dense-trained M1 model. The two-scenario-set, full planner/risk/window sweep
was stopped after more than 25 minutes before it could save results. Risk-
weighted ECBS remains unmeasured here due its runtime. Repeat across more
scenario instances and q values, and revisit risk estimation with task-driven
traffic during the end-to-end phase.
