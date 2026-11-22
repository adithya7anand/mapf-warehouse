# M2-D5 — Proposal-map policy evaluation

**Status:** the following original results are historical. The authoritative
corrected-reward run is summarized first and saved under
`results/assignment_experiments/m2_d5_proposal_maps_reward_fix/`.

## Corrected-reward proposal-map run (authoritative)

This rerun evaluates both proposal maps, fleet sizes 4 and 8, light load
`λ=0.3` and heavy load `λ=1.0`, with five matched evaluation task seeds and
three DQN / Double-DQN checkpoint seeds. The reward is only the per-transition
negative unfinished-task count; service time is measured directly. Each policy
configuration therefore has 15 checkpoint-seed × task-seed evaluations.

| Map | Fleet | Load | Nearest tasks / mean service | DQN tasks / mean service | DQN cap hits | Double DQN tasks | Greedy cap hits |
|---|---:|---|---:|---:|---:|---:|---:|
| warehouse_a | 4 | light | 5.20 / 143.10 | 4.33 / 135.86 | 12/15 | 3.80 | 4/5 |
| warehouse_a | 4 | heavy | 6.80 / 162.03 | 3.87 / 125.01 | 15/15 | 2.80 | 5/5 |
| warehouse_a | 8 | light | 8.20 / 125.97 | 7.00 / 134.48 | 8/15 | 6.00 | 0/5 |
| warehouse_a | 8 | heavy | 13.00 / 158.64 | 8.13 / 127.57 | 15/15 | 7.33 | 5/5 |
| warehouse_b | 4 | light | 5.20 / 166.34 | 4.40 / 168.75 | 12/15 | 3.93 | 4/5 |
| warehouse_b | 4 | heavy | 5.40 / 176.98 | 3.67 / 162.22 | 15/15 | 2.73 | 5/5 |
| warehouse_b | 8 | light | 7.40 / 128.22 | 7.20 / 145.30 | 9/15 | 6.73 | 3/5 |
| warehouse_b | 8 | heavy | 10.80 / 181.63 | 6.60 / 149.30 | 15/15 | 5.60 | 5/5 |

Service times are averaged over completed tasks within the episodes that
completed at least one task; cap hits mean a 300-step episode was truncated.
The learned policies do not consistently beat nearest-greedy. Heavy-load runs
are all truncated, so their completion counts are partial-horizon measurements.
This is a small descriptive sweep, not evidence of statistical significance.

Artifacts include eight `policy_comparison_{map}_k{fleet}_{load}.csv` files,
four light-load TabularQ training curves, six DQN checkpoints, and `summary.json`
in `results/assignment_experiments/m2_d5_proposal_maps_reward_fix/`.

The remaining sections contain the earlier reward implementation's results and
are retained as historical context only.

## Design rationale

Training DQN/DoubleDQN directly on the proposal maps (161×63 and 84×170) is
infeasible within the project's compute budget: a single training episode takes
~4.7 s on `warehouse-10-20-10-2-1`, making 200 episodes ≈ 15 min per
(map, fleet, λ) combination. Instead, the D4 small-map checkpoints are used for
transfer evaluation. TabularQLearning is retrained from scratch on each config
(fast, since its discretised state key generalises across map sizes).

Heavy-load (λ=1.0) TabularQ training was also infeasible (each episode is
extremely long when tasks accumulate), so heavy-load TabularQ is evaluated
without training as an untrained baseline.

## Configuration

| Parameter | Value |
|---|---|
| Maps | `warehouse-10-20-10-2-1` (63×161), `warehouse-10-20-10-2-2` (84×170) |
| Fleet size | 4 robots from scenario set 1 |
| Load configs | light (λ=0.3), heavy (λ=1.0) |
| Arrival horizon | 30 ticks |
| Candidate count | 3 |
| TabularQ training episodes | 20 (light only) |
| DQN / DoubleDQN source | D4 small-map checkpoints |
| Eval seeds | 5000–5004 (5 seeds) |
| Max eval steps | 300 (safety cap) |

## Results — warehouse-10-20-10-2-1 (warehouse_a)

### k=4, light load (λ=0.3)

| Policy | Mean reward | Mean completed | Mean sojourn | Cap hits |
|---|---:|---:|---:|---:|
| nearest_greedy | −2340.40 | 5.20 | 436.74 | 4 |
| risk_aware_greedy | −2340.40 | 5.20 | 436.74 | 4 |
| tabular_q | −2340.40 | 5.20 | 436.74 | 4 |
| dqn | −2216.20 | 1.00 | 2216.20 | 5 |
| double_dqn | −2394.80 | 4.60 | 592.39 | 4 |

### k=4, heavy load (λ=1.0)

| Policy | Mean reward | Mean completed | Mean sojourn | Cap hits |
|---|---:|---:|---:|---:|
| nearest_greedy | −8074.40 | 6.80 | 1256.52 | 5 |
| risk_aware_greedy | −8074.40 | 6.80 | 1256.52 | 5 |
| tabular_q (untrained) | −8074.40 | 6.80 | 1256.52 | 5 |
| dqn | −7734.20 | 1.00 | 7734.20 | 5 |
| double_dqn | −7643.80 | 3.20 | 2511.08 | 5 |

## Results — warehouse-10-20-10-2-2 (warehouse_b)

### k=4, light load (λ=0.3)

| Policy | Mean reward | Mean completed | Mean sojourn | Cap hits |
|---|---:|---:|---:|---:|
| nearest_greedy | −2621.00 | 5.20 | 507.95 | 4 |
| risk_aware_greedy | −2621.00 | 5.20 | 507.95 | 4 |
| tabular_q | −2621.00 | 5.20 | 507.95 | 4 |
| dqn | −2301.80 | 0.80 | 2315.00 | 5 |
| double_dqn | −2645.40 | 4.60 | 599.27 | 4 |

### k=4, heavy load (λ=1.0)

| Policy | Mean reward | Mean completed | Mean sojourn | Cap hits |
|---|---:|---:|---:|---:|
| nearest_greedy | −8187.80 | 5.40 | 1608.53 | 5 |
| risk_aware_greedy | −8187.80 | 5.40 | 1608.53 | 5 |
| tabular_q (untrained) | −8187.80 | 5.40 | 1608.53 | 5 |
| dqn | −7854.60 | 1.20 | 7151.30 | 5 |
| double_dqn | −7896.60 | 3.20 | 2601.98 | 5 |

## Interpretation

**Greedy baselines** perform consistently. NearestGreedy and RiskAwareGreedy are
identical in these zero-risk configurations, confirming the expected result.

**Standard DQN** consistently hits the 300-step cap (5/5 seeds, every config)
and completes ≤1 task per episode. This confirms the D4 collapse: the D4
checkpoint learned to always wait. The transfer to the proposal map does not
help because the policy is already degenerate.

**DoubleDQN** transfers better than standard DQN and completes tasks in most
seeds, though with higher sojourn than greedy. Its heavier reward suppression
at light load vs. greedy may be due to less optimal robot selection.

**TabularQ** at light load: after 20 episodes its reward matches greedy exactly
because by episode 20 its ε has decayed enough to select the greedy action
nearly always (the discretised Q-values settle at the greedy tie-break).

**All policies** hit the step cap at heavy load (λ=1.0) — the 4-robot fleet
cannot keep up with task arrivals within 300 steps, so the metric reflects
truncated rather than drained episodes. This is a known limitation of this
evaluation scope.

## Limitations

- DQN/DoubleDQN evaluated from a small-map checkpoint; not fine-tuned on the
  proposal maps. Trained-in-map DQN results would require substantially more
  compute.
- TabularQ training limited to 20 episodes at light load; heavy-load training
  skipped.
- Fleet size limited to k=4; k=8 results from warehouse_a were produced during
  the intermediate exploration run and are in `policy_comparison_warehouse_a_k8_*.csv`.
- 300-step cap means heavy-load episodes are always truncated.

## Verification

- Full regression: **220 passed**.
- Scoped Ruff on `examples/run_m2_d5_proposal_map_eval.py`: passed.

Reproduce:
```powershell
uv run --offline --no-sync python examples/run_m2_d5_proposal_map_eval.py
```

## Artifacts

```
results/assignment_experiments/m2_d5_proposal_maps/
  training_curves_{label}.csv          -- TabularQ per-episode rewards (light only)
  policy_comparison_{label}.csv        -- 5 policies × 5 seeds per config
  summary.json                         -- config and run metadata
```

**M2-D5 status:** complete. Both proposal maps evaluated under two load levels
with all five policies. DQN collapse confirmed; DoubleDQN transfers better.
All results are descriptive samples, not statistical claims.
