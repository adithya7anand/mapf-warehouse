# Experiment and reproduction plan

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
| M3 proposal-map planning | D5 benchmark scripts; `docs/m3_d5_proposal_map_benchmark.md` | `results/m3_d5_proposal_maps/` |
| M3 congestion execution | `examples/evaluate_m3_congested_execution.py`; `docs/m3_congested_execution_step5.md` | `results/m3_congested_execution/` |
| End-to-end comparison | `examples/run_submission_step7_end_to_end.py`; `docs/end_to_end_step7.md` | `results/end_to_end_step7/` |

## Final end-to-end configuration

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
