> **Historical baseline (2026-10-31):** This is the pre-M3 implementation audit. Its branch, file, and data-availability statements describe that date only. Current proposal-map and end-to-end evidence is indexed in `docs/submission_inventory.md`.

# M3-D0 — Scope and baseline audit

**Audit date:** 2026-10-31  
**Module scope:** Minseong Kim's heuristic-search routing work in the project proposal.  
**Baseline branch:** `master`  
**Baseline commit:** `8b691d88400d682832b7de7cf26ca8a1a0a61bf7`

## Baseline state

The repository has existing uncommitted Module 1 changes and generated results. They are part of this audit baseline and must be preserved. No planner code was changed for M3-D0.

Baseline regression command:

```powershell
uv run pytest -q -p no:cacheprovider
```

Result: **177 passed**.

The Module 3 algorithm files and their tests were not modified for this audit. The source tree has no downloaded `data/movingai` directory or proposal warehouse map assets.

## Proposal requirement map

| Proposal requirement | Existing implementation/evidence | D0 status |
|---|---|---|
| CA* cooperative baseline | `prioritized_planning.py` plans agents in input order with space-time reservations. It acts as a prioritized cooperative baseline, but is not exposed or reported under an explicit `CA*` name. | Present with naming/benchmark mapping to confirm. |
| WHCA* main online planner | `whca_star.py` plans windows with rotating priorities and returns complete paths; it falls back to CBS after stalls. `pure_whca_star.py` is a standalone WHCA* variant with escalation and ablation controls. Neither exposes the proposal's outer execution API that returns the next `w` steps and is called again every `h` steps or on a new goal. | Partial. Rolling windows exist internally; online replanning cadence and changing goals are not represented as a caller-facing loop. |
| ECBS inside each window | `ecbs.py` is a standalone high-level focal CBS variant with optimal low-level constrained A*. No use of `ecbs()` was found in either WHCA* implementation. | Missing as proposed. |
| Risk-aware step cost `1 + beta * rho_t(v)` | `pure_whca_star.py` can add `risk_weight * risk_at(destination)`; `risk_at` is position-only and remains fixed for a planner invocation. | Partial. Static risk costs exist; time-indexed risk updates within the online loop do not. |
| No vertex or swapping conflicts | `conflicts.py` checks both vertex and edge-swap conflicts; completed paths hold agents at their goals. WHCA* and CBS/PBS tests cover conflict-free solutions. | Implemented and tested. |
| CBS optimal reference on small cases | `cbs.py` provides CBS and optional high-level node limit. ECBS tests compare one crossing case against CBS for a 1.5 bound. | Present; broader bound/benchmark coverage remains for later drops. |
| MovingAI warehouse maps | README and benchmark support local map files, but `data/movingai` and the proposal's two warehouse layouts are absent. | Missing evaluation inputs. |
| Sweep `w`, `h`, ECBS weight, and `beta` | WHCA* window-size and synthetic risk-weight experiments exist. No `h` cadence or windowed-ECBS weight is wired into an online planner. | Partial; the full proposal sweep cannot yet be run. |
| Routing metrics and deadlock evidence | WHCA* ablation reports success, makespan, cost ratio, and Wilson intervals over 100 generated aisle cases plus saved stress cases. Scaling smoke reports success, runtime, memory, and path-cost summaries for a tiny synthetic run. | Synthetic evidence exists; proposal-map evidence and complete delay/throughput metrics are missing. |

## Existing evidence inventory

- `results/whca_ablation_full/ablation_results.csv` and `ablation_summary.csv`: full configured Pure WHCA* ablation over generated aisle instances and saved stress scenarios.
- `docs/whca_failure_analysis.md`: analysis of WHCA* success, cost, window sizes, and reproduced failure modes.
- `results/scaling_smoke/`: two-instance synthetic smoke run; use only as a plumbing check, not as scale evidence.
- `examples/benchmark_risk_aware_whca.py` and related density, robustness, generalization, and sensitivity scripts: synthetic risk-aware Pure WHCA* experiments.
- `tests/test_cbs.py`, `tests/test_ecbs.py`, `tests/test_pbs.py`, `tests/test_prioritized_planning.py`, `tests/test_whca_star.py`, `tests/test_pure_whca_star.py`, and `tests/test_conflicts.py`: planner and conflict tests included in the passing full suite.

## D0 decisions for subsequent drops

1. Preserve the current commit and uncommitted Module 1 work; do not reset the working tree.
2. Treat the existing `prioritized_planning` implementation as the candidate CA* baseline until its behavior and naming are confirmed in D1.
3. Build the proposal's online `h`/`w` controller before wiring windowed ECBS or time-varying HMM risk.
4. Keep CBS as the small-instance cost reference and make planner budget exhaustion distinct from proven infeasibility.
5. Obtain the two proposal warehouse maps and compatible MovingAI scenarios before claiming proposal-scale routing results.
6. Preserve the full Pure WHCA* ablation as existing evidence; do not overwrite it while adding the proposal-matched benchmark.

## Exit gate

**M3-D0 passes:** the current revision and working-tree state are recorded, the full suite passes, and proposal requirements are mapped to existing code and evidence. No planner changes were needed for this audit.
