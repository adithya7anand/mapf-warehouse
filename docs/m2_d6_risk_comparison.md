> **Historical M2-D6 result:** This is the bounded warmup-snapshot experiment. The live sparse-sensing/shared-execution follow-up is documented in `docs/m2_shared_simulation_step6.md`, and the proposal-map end-to-end follow-up is in `docs/end_to_end_step7.md`.

# M2-D6 — Risk condition comparison

**Status:** bounded two-seed integration acceptance completed on both proposal
maps. The earlier sections below are historical where they conflict with the
corrected-reward, rolling-WHCA* run summarized here.

## Corrected-reward integrated run (authoritative)

Runner: `examples/run_m2_d6_risk_comparison.py`  
Artifacts: `results/assignment_experiments/m2_d6_integrated_whca_balanced_risk/`

Both proposal maps were run with four robots, `λ=0.3`, five arrival ticks,
two matched evaluation seeds (6000, 6001), and a 250-step drain cap. Nine
policies were compared: nearest-greedy, risk-aware greedy, tabular Q, three DQN
checkpoints, and three Double-DQN checkpoints. Every run drained before the
cap and the rolling planner recorded zero failed windows.

| Map | Condition | Nearest completed / mean service | DQN mean service | Double-DQN mean service | Cap hits |
|---|---|---:|---:|---:|---:|
| warehouse_a | no-risk | 1.50 / 97.25 | 99.83 | 103.17 | 0/18 |
| warehouse_a | HMM risk | 1.50 / 97.25 | 98.75 | 101.83 | 0/18 |
| warehouse_a | oracle planner | 1.50 / 97.25 | 98.75 | 101.83 | 0/18 |
| warehouse_b | no-risk | 1.50 / 96.25 | 101.08 | 109.50 | 0/18 |
| warehouse_b | HMM risk | 1.50 / 96.25 | 98.67 | 111.33 | 0/18 |
| warehouse_b | oracle planner | 1.50 / 96.25 | 98.67 | 111.33 | 0/18 |

Results are descriptive over two evaluation seeds and are not significance
tests. Learned checkpoints did not consistently improve on nearest-greedy.

The policy-visible `risk_at` callback is either absent (no-risk) or the M1
learned `RiskMap` posterior. In the oracle-planner condition, true hidden-state
risk is passed only through the separate `planning_risk_at` callback and does
not enter policy observations or replay. The planner uses `risk_weight=0.3`;
assignment `RiskAwareGreedy` uses weight 5.0. A static-risk wait penalty of 1.3
prevents repeated replanning from favoring indefinite waiting; it is opt-in and
the default M3 planner behavior remains unchanged.

The 250-step diagnostic at route-risk weight 5.0 was also retained in
`m2_d6_integrated_whca_progress_fix/`. It caused frequent cap hits. That result
motivated the separate, lower M3 route-risk weight in the accepted run; it is
not pooled with the final data.

## Historical report (superseded)

The following sections are retained as historical context; their single-map
results and earlier oracle wiring are superseded by the separated callbacks and
the two-map artifacts above.

## Objective

Evaluate all five policies under three matched conditions using the M1-C3 learned
RiskMap and M3-D5 segment mappings. The three conditions use identical warehouse,
robot starts, task streams, and seeds.

## Integration

`TaskAssignmentEnvironment(risk_at=risk_map.risk)` wires the M1 posterior
estimate into candidate features:
- `CandidateFeatures.pickup_path_risk_sum` = sum of `risk_map.risk(cell)` over
  the pickup A* path (cells entered, excluding start).
- `AssignmentObservation.global_features[7]` = mean estimated risk across all
  valid cells.

Oracle risk (P(CONGESTED or BLOCKED) from true hidden states) is passed as a
static dict at evaluation time only. It never enters policy observations,
`remember()`, or `select_action`; it is an upper-bound reference only.

A fresh `SimulationEnvironment` is warmed up for 10 steps per seed before each
assignment episode. Both the HMM estimator (using the M1-C3 learned model) and
the oracle extractor use the same seed and hidden process, so the risk fields
are matched.

## Configuration

| Parameter | Value |
|---|---|
| Map | `warehouse-10-20-10-2-1` (63×161, 5,699 cells, 1,201 segments) |
| Fleet size | 4 |
| Arrival rate λ | 0.3 (light) |
| Arrival horizon | 30 |
| Warmup steps | 10 |
| Missing probability | 10% |
| Risk weight (RiskAwareGreedy) | 5.0 |
| Eval seeds | 6000–6003 (4 seeds) |
| Max eval steps | 300 |
| Learned model | `results/hmm_segment_learning_m1_c3/learned_model.json` |

## Results — warehouse_a, light load

| Policy | no_risk reward | hmm_risk reward | oracle reward | no_risk compl | hmm compl | oracle compl |
|---|---:|---:|---:|---:|---:|---:|
| nearest_greedy | −2101.5 | −2101.5 | −2101.5 | 4.5 | 4.5 | 4.5 |
| risk_aware_greedy | −2101.5 | **−1998.2** | −2019.8 | 4.5 | 4.0 | 3.8 |
| tabular_q | −2101.5 | −2101.5 | −2101.5 | 4.5 | 4.5 | 4.5 |
| dqn | −2014.8 | −2014.8 | −2014.8 | 1.2 | 1.2 | 1.2 |
| double_dqn | −1914.8 | −2152.0 | −2139.0 | 3.2 | 4.5 | 4.5 |

## Interpretation

**NearestGreedy** is unchanged across all three conditions. This is expected: it
selects the robot by pickup distance alone and ignores risk regardless of what
`risk_at` provides. The cost-of-uncertainty gap is zero for this policy.

**RiskAwareGreedy** shows the only clear risk benefit: HMM-risk improves mean
reward from −2101.5 to −1998.2 (+103 reward, ~5%). Oracle improves it to −2019.8
(+81 reward). Counterintuitively, HMM-risk performs slightly better than oracle
here — this is likely because the approximate HMM risk is smoother than the
binary oracle (0/1) and avoids over-routing. This is a 4-seed descriptive result,
not a general claim.

**TabularQ** is unchanged across conditions. Its discretised state key encodes
`mean_risk` with low resolution, and 20 training episodes are insufficient to
learn a meaningful risk-sensitive policy.

**Standard DQN** is unchanged — it always waits and ignores risk input.

**DoubleDQN** degrades slightly under HMM and oracle risk (higher completion, same
sojourn range), suggesting the risk features change candidate scoring but not
always in a beneficial direction with the D4 checkpoint.

## Cost-of-uncertainty analysis

For NearestGreedy (the only policy where the HMM risk strictly doesn't affect
decisions), the gap is 0 — confirming the analysis method works. For
RiskAwareGreedy, the oracle benefit is +81 reward and the HMM benefit is +103
reward (larger than oracle in this sample, as noted above). A well-trained
risk-aware DQN would be the more meaningful subject for this analysis; this
scope demonstrates the pipeline is wired correctly.

## Guardrail verification

- The oracle risk dict was constructed from `sim.last_hidden_states` after
  warmup and passed only to `TaskAssignmentEnvironment(risk_at=...)`. It does
  not enter `DQNAgent.remember()`, `select_action(explore=True)`, or any replay
  transitions.
- The HMM `RiskMap` was updated from synthetic reports (10% missing) using the
  M1-C3 learned model parameters, not the generator's true parameters.

## Limitations

- Results cover one map (warehouse_a) and one load configuration (λ=0.3). 
  warehouse_b was excluded because the 9,776-cell observation scan makes each
  episode step too slow for the current compute budget.
- Risk is static within each episode (snapshot at warmup end; not updated during
  assignment). A live-updating RiskMap would require calling `update()` per tick.
- The evaluation uses abstract single-agent A* paths, not M3's conflict-free
  rolling planner. The risk path feature reflects the path the robot would take
  without congestion delays.
- DQN/DoubleDQN agents are from the D4 checkpoint and have not learned to use
  risk features effectively.

## Verification

- Full regression: **220 passed**.
- Scoped Ruff on `examples/run_m2_d6_risk_comparison.py`: passed.

Reproduce:
```powershell
uv run --offline --no-sync python examples/run_m2_d6_risk_comparison.py
```

## Artifacts

```
results/assignment_experiments/m2_d6_risk_comparison/
  risk_condition_warehouse_a_light.csv  -- 3 conditions × 5 policies × 4 seeds
  summary.json
```

**M2-D6 status:** complete for warehouse_a light load. RiskMap integration
verified: M1-C3 learned model and M3-D5 segment mappings feed candidate risk
features. RiskAwareGreedy shows a measurable (5%) improvement under HMM risk.
Oracle risk is an evaluation-only input with no hidden state leaking into policy.
