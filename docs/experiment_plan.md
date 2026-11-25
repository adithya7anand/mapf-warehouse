# Experiment and reproduction plan

This page indexes existing baseline evidence. For new submission experiments,
use the [completion plan](completion_plan.md) and its
[scope/budget supplement](experiment_budget.md); the configuration below is a
historical integration sample, not the frozen final-paper experiment.

Drop 3 adds the [shared harness](experiment_harness.md),
[validated pilot report](drop03_acceptance.md),
[seed protocol](../configs/experiments/protocol.json), and
[120-case system configuration](../configs/experiments/e9_system.json).
The new system grid has not been executed on held-out seeds. The baseline
commands below remain historical evidence sources.

Drop 4 adds the [M1 E1–E3 methods](m1_experiments.md),
[study configuration](../configs/experiments/m1_study.json), and
[acceptance record](drop04_acceptance.md). Its four estimators use identical
observed logs; validation artifacts and the bounded refinement remain separate
from the held-out study under `results/paper/m1/`.

Drop 5 adds [shared-simulator M2 E4–E5 methods](m2_experiments.md), the
[training configuration](../configs/experiments/m2_study.json), the
[frozen held-out grid](../configs/experiments/m2_e5_evaluation.json), and the
[acceptance record](drop05_acceptance.md). Nine 1,000-episode training runs
are saved under `results/paper/m2/train-v1/`; the completed 330-case held-out
comparison and 90 diagnostic replays are under `results/paper/m2/e5-v1/`.
Seven PNG/PDF figures and complete seed-level comparisons retain the negative
learned-policy result. The older M2 evidence below remains
separate because its training and execution settings differ.

Drop 6 adds [M3 E6–E8 methods](m3_experiments.md), the
[frozen configuration](../configs/experiments/m3_study.json) and the
[acceptance record](drop06_acceptance.md). Two validation pilots are saved
under `results/paper/m3/pilot-v1/` and `pilot-v2/`. The completed held-out
study (550 jobs) and its five figures are under `results/paper/m3/heldout-v1/`.
Older M3 outputs below describe the routing code before Drop 2.

This project evaluates probabilistic estimation, task assignment, and MAPF
routing with synthetic hidden aisle congestion and MovingAI warehouse maps.
Result files retain configuration, seeds, per-run measurements, and aggregate
summaries where available. Capped runs are censored and must not be counted as
completed missions.

## Evidence map

| Question | Runner / report | Saved outputs |
|---|---|---|
| M1 baselines and robustness | `examples/benchmark_risk_baselines.py`, `examples/evaluate_hmm_estimation_robustness_m1_c2.py`; `docs/module1_handoff.md` | `results/drop3d_baselines/`, `results/hmm_estimation_robustness_m1_c2/` |
| M1 learned segment model | `examples/train_evaluate_hmm_segments_m1_c3.py`; `docs/module1_handoff.md` | `results/hmm_segment_learning_m1_c3/` |
| M1 sparse proposal-map reports | `examples/evaluate_m1_sparse_proposal_maps.py`; `docs/m1_sparse_report_revalidation.md` | `results/m1_sparse_proposal_maps/` |
| M2 policy comparisons | `examples/run_m2_d4_multiseed.py`, `examples/run_m2_d5_proposal_map_eval.py`; milestone docs | `results/assignment_experiments/m2_d4_multiseed_reward_fix/`, `m2_d5_proposal_maps_reward_fix/` |
| M2 live simulation sensitivity | `examples/run_m2_step6_shared_simulation.py`; `docs/m2_shared_simulation_step6.md` | `results/assignment_experiments/m2_step6_shared_simulation/` |
| Drop 5 M2 final training and held-out policy comparison | `mapf_warehouse.experiments m2`; [acceptance](drop05_acceptance.md) and [methods](m2_experiments.md) | `results/paper/m2/train-v1/`, `results/paper/m2/e5-v1/` |
| M3 proposal-map planning | D5 benchmark scripts; `docs/m3_d5_proposal_map_benchmark.md` | `results/m3_d5_proposal_maps/` |
| Drop 6 M3 live routing, sweeps, static replication and CBS references | `mapf_warehouse.experiments m3`; [methods](m3_experiments.md) and [acceptance](drop06_acceptance.md) | `results/paper/m3/` |
| M3 congestion execution | `examples/evaluate_m3_congested_execution.py`; `docs/m3_congested_execution_step5.md` | `results/m3_congested_execution/` |
| End-to-end comparison | `examples/run_submission_step7_end_to_end.py`; `docs/end_to_end_step7.md` | `results/end_to_end_step7/` |

## Historical Step 7 configuration

The recorded Step 7 run uses both proposal maps, seeds 7300 and 7301, four
robots, `arrival_rate=0.3`, 10 arrival ticks, three candidates, 10% report
missingness among eligible sensors, movement delay probability 0.2, rolling
WHCA* window 8, route-risk weight 0.3, and wait penalty 1.3. The assignment
policy is `RiskAwareGreedy(risk_weight=5.0)`. It compares zero risk, live M1
risk, and true-state planner risk with the same task seeds. One of 12 missions
was censored at 500 ticks; full per-episode results are saved.

## Interpretation limits

- HMM inputs and hidden congestion are synthetic. There is no real sensor data
  or field calibration.
- Sparse sensing covers less than 1% of segment-ticks on the proposal maps;
  most eligible sensor readings are present, but most segments are not
  observable at a given tick.
- DQN/Double-DQN results do not support a claim of beating greedy assignment.
- Current proposal-map integration uses two seeds and a greedy policy. It is
  an end-to-end wiring/behavior sample, not a statistical hypothesis test.
- Risk-weighted ECBS under congestion and broader proposal-map M2 training are
  still unmeasured or incomplete.

For setup, commands, and a current status summary, see the project
[`README`](../README.md) and
[`submission_readiness_report.md`](submission_readiness_report.md).

Drop 7 preparation is recorded in [E9 methods](system_experiments.md) and
[acceptance](drop07_acceptance.md): 120 primary cases, 36 focused heavy-load
cases, all-metric paired tables and archive-safe trajectory matching. Final
execution is pending the required source/config commit approval.
