# M2-R1 — Observation-cost reduction

**Status:** complete for the global mean-risk observation feature.

## Change

`TaskAssignmentEnvironment.observation()` no longer scans every traversable cell when risk is omitted; the known no-risk mean is zero. A caller may opt into `cache_static_risk_summary=True` when its risk callback represents a static snapshot. `refresh_risk_summary()` recomputes the cached mean after the caller updates that snapshot. Dynamic callbacks remain uncached by default and are read on each observation.

Candidate path risk is still evaluated from the supplied callback when candidate features are built. The cache applies only to the global mean-risk summary.

## Benchmark

100 repeated `observation()` calls on four-robot proposal-map environments, using the default no-risk configuration:

| Map | Before | After | Approx. speedup |
|---|---:|---:|---:|
| warehouse A, 63×161 | 0.3476 s | 0.0009 s | 386× |
| warehouse B, 84×170 | 0.4983 s | 0.0009 s | 553× |

These are observation microbenchmarks, not full training-episode runtimes; they do not substantiate a 0.05 s episode target. With static risk `0.25`, the cached mean remained `0.25`; correctness and explicit refresh are covered by tests. A changing callback without caching reflected changes on the next observation.

## Verification

- Focused assignment tests: **26 passed**.
- Full project regression: **222 passed in 2.90 s**.
- M2-scoped Ruff: **passed**.
- No experiment scripts were rerun and no dependencies were installed.

**M2-R1 gate: pass.** Proceed to M2-R2 diagnosis and controlled DQN/Double-DQN training.
