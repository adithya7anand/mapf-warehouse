# M3-D6 — Integration and final acceptance

## Objective

Connect Module 1's segment-level `RiskMap` to Module 3's online multi-agent
WHCA*/ECBS rolling-window interface. Validate no-risk and learned-HMM-risk
windows on the proposal maps, and run the full regression to check that the
existing interfaces remain compatible.

## Integration API

`plan_rolling_window_with_risk_map` is exported from
`mapf_warehouse.integration`. It accepts the warehouse, current agents, a
`RiskMap`, window and commit lengths, WHCA* or ECBS selection, and risk weight.
The function uses `RiskMap.risk(position)` as a static risk callback during
that planning call. The caller updates the map with new observations and calls
again after executing the committed prefix or when goals change. Setting
`risk_weight=0` uses the same rolling planner without risk costs.

The adapter checks that the RiskMap belongs to the same warehouse, that risk
weight is finite and non-negative, and that the map covers every traversable
cell. This prevents a partial segment mapping from silently invoking
independent per-cell fallback behavior in this integration path. The existing
single-agent `plan_with_risk_map` API remains available and unchanged.

## Proposal-map acceptance run

`examples/accept_m3_d6_integration.py` loads each C1 segment mapping and the
learned M1-C3 HMM model. It uses scenario set 1, two agents, 10 warm-up steps,
and 10% missing observations. For each proposal map, the run generates a
matched no-risk window (`beta=0`) and learned segment-HMM-risk window
(`beta=5`), both using rolling ECBS with `w=8`, `h=4`, and a 25-node cap.
Separate environments use the same map-specific seed, so each condition has
the same generated hidden process and observations through warm-up.

| Map | Condition | Risk cells | Result | Runtime (s) |
|---|---|---:|---:|---:|
| `warehouse-10-20-10-2-1` | No risk | 5,699 | Pass | 0.029 |
| `warehouse-10-20-10-2-1` | Segment HMM | 5,699 | Pass | 0.973 |
| `warehouse-10-20-10-2-2` | No risk | 9,776 | Pass | 0.035 |
| `warehouse-10-20-10-2-2` | Segment HMM | 9,776 | Pass | 0.813 |

Every returned window covered the expected agents and horizon, began at the
provided positions, used only valid cells and legal steps, had conflict-free
paths, and returned the requested committed prefixes. The D5-C2 experiment
provides matched oracle-risk route comparisons on the same proposal maps and
scenario sets 1-5. Together these checks cover no-risk, HMM-risk, and oracle
conditions; oracle risk is an evaluation baseline and is not supplied through
the operational RiskMap adapter.

Artifact: `results/m3_d6_integration/rolling_riskmap_acceptance.csv`.

Reproduce from the repository root:

```powershell
uv run python examples/accept_m3_d6_integration.py
uv run pytest -q -p no:cacheprovider
```

## Verification

- Focused integration tests: **8 passed**.
- Final full project regression: **196 passed**.
- Ruff on the integration package, integration tests, and acceptance runner:
  passed.
- Both proposal maps passed in both no-risk and learned segment-HMM modes.

The full-regression increase from 192 to 196 is the four new D6 integration
tests. Existing Module 1 behavior was retained; the single-agent controller
entry point was not changed.

## Acceptance limits

This is an integration and window-level acceptance, not a deployment claim.
The D6 runner selects one two-agent instance from scenario set 1 per map and
validates a single planned window rather than executing a complete warehouse
mission. Risk is held constant within each window and refreshed only when the
caller invokes the adapter again. D5's C2/C3/C4 results remain the broader
multi-scenario routing and sensitivity evidence. Risk-aware rolling WHCA*
failures at higher weights remain open; this acceptance run uses ECBS.

**M3-D6 status:** complete for the documented integration scope. The
RiskMap-to-rolling-planner interface is available, proposal-map acceptance
checks pass, and the full project regression passes.

**Later full-execution evidence:** the live M1/M2/M3 proposal-map sample is
reported in [`end_to_end_step7.md`](end_to_end_step7.md). It executes rolling
WHCA* under hidden congestion and includes a censored oracle mission; it does
not change the limited window-level scope recorded above.
