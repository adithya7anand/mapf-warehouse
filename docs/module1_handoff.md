# Module 1 — Final acceptance and handoff (M1-C5)

> This is the historical C1–C5 handoff. The submission's newer matched E1–E3
> studies, convergence diagnostics and reproducible figures are documented in
> [Drop 4 acceptance](drop04_acceptance.md) and [M1 methods](m1_experiments.md).
> Historical test counts and lint observations below describe that earlier run.

**Owner:** Adithya Anand  
**Scope:** Probabilistic congestion estimation, segment-level risk projection, and single-route risk-aware planning.

## Acceptance decision

Module 1 is accepted for integration and demonstration in the project's synthetic warehouse simulator. Its HMM, baselines, missing-observation behavior, segment-level `RiskMap`, learned-model loading, and risk-aware A* path are implemented and covered by the regression suite.

**Follow-on sparse-report evidence:** proposal-map proximity sensing and live
shared-simulator use are assessed in
[`m1_sparse_report_revalidation.md`](m1_sparse_report_revalidation.md) and
[`end_to_end_step7.md`](end_to_end_step7.md). These later results report less
than 1% eligible segment-ticks and do not replace the synthetic C1-C4 results
above; the model artifact still reflects the denser C3 training sequences.

This acceptance does not claim validation on real warehouse sensor data or multi-robot traffic. C1–C4 results use the project's synthetic congestion generator. M1-C3 had only one converged restart in the recorded three-restart run. M1-C4 is a paired, single-route, static-snapshot experiment under the learned model's own simulator; it is a routing integration check, not independent evidence that learned routing will improve a real deployment.

## Evidence from the final acceptance run

| Drop | Evidence | Result |
|---|---|---|
| M1-C1 | 10 seeds × 100 steps; 45,000 cell-step samples per predictor; 10% missing observations. | Binary Brier: known-parameter HMM 0.1093, last observation 0.1387, observation-only current report 0.1469, stationary distribution 0.2483, static initial prior 0.3065. Lower is better. |
| M1-C2 | 30 seeds × 100 steps across five emission-noise levels and four missingness rates; 4,500 samples per seed/condition. | Full grid regenerated. At zero added noise, mean accuracy decreased from 78.6% with no missing reports to 67.0% at 50% missing. The estimator uses the matched generating parameters, so this measures filtering robustness, not learned-parameter robustness. |
| M1-C3 | 24 training sequences (8 segments × 3 seeds), sequence length 100; 3 restarts; 3 held-out seeds × 100 steps. | One restart converged and was selected (254 iterations); the other two reached the 300-iteration cap. Held-out accuracy 75.2%, binary Brier 0.1180, multiclass log-loss 0.6195, combined parameter MAE 0.0681. Fit runtime 64.2 seconds. |
| M1-C4 | 30 paired routes, standard A* versus learned-risk A*, risk weight 5. | Both averaged 11 moves. Learned-risk A* changed the route in 25/30 cases; it had fewer congested moves in 19, equal in 11, and more in 0. Mean congested moves: 3.37 versus 5.90. |
| Regression | `uv run pytest -q -p no:cacheprovider` | **177 passed**. |
| Module 1 lint | Ruff on touched Module 1 source, scripts, and tests | Passed. |

## Reproduce the acceptance run

Run from the repository root with the project's `uv` environment:

```powershell
uv run python examples/benchmark_risk_baselines.py
uv run python examples/evaluate_hmm_estimation_robustness_m1_c2.py
uv run python examples/train_evaluate_hmm_segments_m1_c3.py `
  --training-seeds 3 --heldout-seeds 3 `
  --sequence-length 100 --heldout-steps 100 `
  --restarts 3 --max-iterations 300 --tolerance 0.0001
uv run python examples/evaluate_learned_hmm_routing_m1_c4.py --seeds 30
uv run pytest -q -p no:cacheprovider
```

The C3 defaults now write to `results/hmm_segment_learning_m1_c3`, which is the C4 evaluator's default model location. The recorded C3 command intentionally uses a smaller, reproducible run than its slower defaults.

## Interfaces for the routing team

- Construct `RiskMap(warehouse, model=learned_model, cell_to_segment=...)` to maintain one HMM belief per segment and project its risk to member cells.
- Feed reports with `risk_map.update(position, observation)`. Use `None` for a missing report.
- Call `plan_with_risk_map(warehouse, start, goal, risk_map, risk_weight=...)` after observations have updated the map.
- Load the fitted model artifact with `load_hmm_model("results/hmm_segment_learning_m1_c3/learned_model.json")`.
- The planner uses a static risk snapshot per route plan. Replanning and multi-agent conflict handling remain the caller's responsibility.

## Artifacts

- C1 baseline comparison: `results/drop3d_baselines/baseline_comparison_summary.txt` and `baseline_comparison.csv`.
- C2 robustness grid: `results/hmm_estimation_robustness_m1_c2/`.
- C3 learned model, restart diagnostics, held-out scores, and calibration: `results/hmm_segment_learning_m1_c3/`.
- C4 paired routing comparison: `results/m1_c4_learned_routing/routing_comparison.csv`.

## Remaining limitations

- All reported evidence is synthetic and generated from known HMM dynamics. Real sensor calibration and out-of-distribution validation are still needed.
- C3 convergence is fragile across random initializations; only one of three restarts converged in the final recorded run. Increase restarts/iterations and investigate convergence before relying on a trained model outside this demonstration.
- C4 uses a single route, a single risk weight, and one observation snapshot; it does not model travel delay, changing risk while traversing, or robot-robot conflicts.
- Repository-wide Ruff is not a clean gate: the full-repository check reports additional diagnostics in other experiment/legacy files. Ruff passed for the Module 1 files in scope.
