> **Historical acceptance snapshot:** This records the original M2-D7 bounded acceptance. Its static-risk and sparse-sensing limitations describe that run. Later live shared-simulator evidence is in `docs/m2_shared_simulation_step6.md` and `docs/end_to_end_step7.md`; use `docs/submission_readiness_report.md` for the consolidated current assessment.

# M2-D7 — Final acceptance and handoff

**Status:** M2 implementation and bounded evaluation are complete. The
proposal's learned-policy superiority hypothesis is not supported by these
experiments; the negative result and compute/scale limits remain explicit.

## Acceptance checklist

| Check | Result |
|---|---|
| D3–D6 implementation/evaluation scripts run | ✓ Completed; final D6 uses integrated WHCA* |
| Full regression passes | ✓ **230 tests passed** |
| Scoped Ruff on changed M2/M3 integration files | ✓ Passed |
| Full-project Ruff | ⚠ 14 findings in seven unchanged legacy evaluation scripts |
| D3: DQN implementation verified and smoke-trained | ✓ 6/6 gate checks pass; bootstrap target divergence confirmed |
| D4: corrected-reward comparison | ✓ 5 policies, 3 training seeds × 10 evaluation seeds |
| D5: proposal maps | ✓ Both maps × fleet sizes 4/8 × light/heavy load; 5 evaluation seeds |
| D6: M1/M3 integration | ✓ Both maps, no-risk/HMM/oracle planner conditions, 2 evaluation seeds |
| No hidden state in policy observations | ✓ (see guardrail section) |
| D4 checkpoints saved | ✓ Three DQN and three Double-DQN checkpoints in `m2_d4_multiseed_reward_fix/` |
| D3 checkpoints saved | ✓ `m2_d3_smoke/dqn_smoke.npz`, `double_dqn_smoke.npz` |

## Test count trajectory

| Milestone | Tests passing |
|---|---:|
| D0 baseline (M3-D6) | 196 |
| D1 (task generator + environment) | 208 |
| D2 (greedy baselines + tabular Q) | 213 |
| D3 (DQN acceptance, +4 new tests) | 220 |
| Final full regression after M2/M3 integration | **230** |

## Reproduce all D3–D6 results

```powershell
# D3 — DQN smoke training
uv run --offline --no-sync python examples/run_m2_d3_dqn_smoke.py

# D4 — Corrected-reward multiseed comparison (100 training episodes × 3 seeds)
uv run --offline --no-sync python examples/run_m2_d4_multiseed.py

# D5 — Proposal-map evaluation (uses D4 checkpoints)
uv run --offline --no-sync python examples/run_m2_d5_proposal_map_eval.py

# D6 — Risk condition comparison
uv run --offline --no-sync python examples/run_m2_d6_risk_comparison.py

# Full regression (set --basetemp to a writable local directory)
uv run --offline --no-sync pytest -q -p no:cacheprovider --basetemp .pytest-tmp
```

## Artifact index

```
results/assignment_experiments/
  m2_d3_smoke/
    learning_curves.csv                    D3 training curves (200 ep)
    smoke_summary.json                     D3 gate check results
    dqn_smoke.npz                          D3 DQN checkpoint
    double_dqn_smoke.npz                   D3 DoubleDQN checkpoint
  m2_d4_multiseed_reward_fix/
    learning_curves.csv                    D4 100-episode curves × 3 seeds
    policy_comparison.csv                  D4 policies × 30 evaluations
    summary.json                           D4 corrected-reward metrics
    dqn_seed{101,202,303}.npz              DQN checkpoints
    double_dqn_seed{101,202,303}.npz       Double-DQN checkpoints
  m2_d5_proposal_maps_reward_fix/
    policy_comparison_{map}_k{fleet}_{load}.csv  D5 eight configurations
    training_curves_{label}.csv            D5 light-load TabularQ curves
    summary.json                           D5 metadata
  m2_d6_integrated_whca_balanced_risk/
    risk_condition_{warehouse_a,warehouse_b}_light.csv  D6 matched results
    summary.json                           D6 config and aggregates
```

## Infrastructure change (D4)

`evaluate_policy_episode` in `src/mapf_warehouse/assignment/baselines.py`
was given a `max_steps=10_000` parameter (default) to prevent infinite
episodes when a policy always selects wait. This is backward-compatible; all
existing tests pass. Well-behaved policies terminate naturally; only degenerate
policies hit the cap.

## Guardrail verification

- **No hidden state in operational policy inputs.** Final D6 assignment features
  use no risk or the M1 learned `RiskMap` posterior. In the oracle-planner
  condition, true hidden-state risk is provided only through the separate
  `planning_risk_at` callback; it is not used in observations, replay, or
  training. Earlier D6 runs with different callback wiring are historical and
  are not the accepted results.
- **M1/M3 interfaces are exercised.** D6 uses `RiskMap.risk`, the learned HMM,
  `SimulationEnvironment`, and M3 `plan_whca_window` through the optional
  rolling-planner mode. Independent A* remains the default for training and
  D4/D5.
- **M3 planner option is bounded.** `risk_wait_penalty` is opt-in; default M3
  planning costs are unchanged. The risk-aware D6 run uses route weight 0.3 and
  wait penalty 1.3, separately from assignment feature weight 5.0.

## Summary of findings

| Finding | Evidence |
|---|---|
| Greedy remains the strongest D4 baseline | Corrected reward: same completed-task count, shorter service time, and higher throughput than DQN/DDQN |
| Learned policies do not consistently improve | Corrected D4/D5 results show longer service and/or fewer completions; DQN superiority is not established |
| Assignment runs through M3 conflict-free planning | D6: both maps, all conditions drained, zero failed planner windows in the two-seed run |
| Static high route-risk weight can stall progress | D6 weight-5 diagnostic hit the cap; final integration used separate route weight 0.3 and an opt-in wait penalty |
| Risk-aware greedy had no measurable difference in bounded D6 sample | Greedy metrics matched across no-risk/HMM/oracle planner conditions; descriptive only |

## Documented limitations

1. **Training still uses abstract movement.** D4/D5 train and compare policies
   with independent single-agent A* movement for speed. D6 separately exercises
   optional conflict-free WHCA* execution; the learners were not trained in
   that coupled environment.

2. **Synthetic full-coverage observations.** The `SimulationEnvironment` issues
   one observation per segment per step. The proposal's sparse robot-proximity
   reporting (robots only report when in or adjacent to a segment) is not
   implemented. HMM posteriors are better-informed than they would be under
   real conditions.

3. **DQN performance is weak.** At 100 training episodes per seed, DQN and
   Double-DQN did not beat nearest-greedy on D4 throughput/service time; D5
   proposal-map episodes frequently hit the 300-step cap. More training or a
   revised state/reward design may help, but has not been validated.

4. **Limited D6 sample.** D6 uses two evaluation seeds, a five-tick arrival
   window, and a static post-warmup RiskMap snapshot. It does not establish a
   general throughput benefit or simulate congestion-induced travel delay.

5. **Partial heavy-load horizon.** D5 heavy-load episodes all reach the
   300-step cap. Their completion counts are partial-horizon measurements.

**M2-D7 status:** implementation and bounded acceptance complete. Full project
regression passes at 230 tests; scoped Ruff passes on touched files. M2-DQN
performance remains below the greedy baseline, and the proposal's learning
hypothesis is not claimed as confirmed.
