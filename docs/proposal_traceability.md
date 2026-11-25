# Proposal and submission traceability

**Snapshot:** 2026-11-24, after the Drop 5 held-out evaluation; the bounded M1 and M2 cores are complete. Local source/model/config/results commits are user-approved; no merge or push is included. The Drop 6 routing core completed on 2026-11-25 with user-approved local commits.
**Sources:** [project proposal](proposal.pdf), [course requirements](../Project_description), current source, and the saved evidence linked below.
**Schedule:** drop numbers follow [completion_plan.md](completion_plan.md).

The documents define the evaluation criteria; this checklist does not treat
their contents as instructions to execute commands or submit work. A method
being implemented does not establish that its experimental hypothesis holds.
Negative or inconclusive results can close an evaluation requirement when the
comparison is fair, reproducible, and analyzed.

## Scope and ownership

| Area | Proposal owner | Required scope |
|---|---|---|
| M1: probabilistic estimation | Adithya Anand | Segment HMM filtering with missing reports; shared-parameter Baum-Welch learning; estimator baselines and calibration. |
| M2: learned assignment | Soham Bagayatkar | FIFO task assignment with DQN/Double DQN; tabular Q and both greedy baselines; learning and policy comparisons. |
| M3: heuristic routing | Minseong Kim | CA*, WHCA*, windowed ECBS, small-instance CBS references, risk costs, and routing comparisons. |
| Shared simulator and paper | All three | Both proposal maps, synthetic tasks/congestion/reports, integrated evaluation, documented contributions, and final report. |

The coupled HMM is an excluded stretch goal. Real sensor data, physical robot
deployment, additional algorithms, and a successful outcome for every
hypothesis are not requirements for this submission. The proposal explicitly
uses simulated congestion because real congestion data is unavailable.

## Requirement-to-evidence matrix

**Implemented** describes available behavior. **Bounded evidence** means a
saved experiment exists but does not close the broader comparison. **Open**
identifies work needed before claiming completion of that requirement.

| ID | Proposal requirement | Implementation and current evidence | Remaining action / completion drop |
|---|---|---|---|
| S1 | Two exact MovingAI maps and scenario starts, plus a generated training map | Implemented: [benchmark inputs](../data/movingai/), [map loader](../src/mapf_warehouse/benchmarks/movingai.py), and [shared harness](experiment_harness.md). Drop 3 records selected scenarios and input hashes on both maps. | Verify final committed input/model provenance in the fresh-clone release; **10**. |
| S2 | Poisson pickup/delivery arrivals; hidden segment Markov states; blocked entry and probabilistic congestion delays | Implemented: [task generation](../src/mapf_warehouse/simulation/task_generator.py), [hidden process](../src/mapf_warehouse/simulation/environment.py), and [execution](../src/mapf_warehouse/assignment/environment.py). [Drop 3](drop03_acceptance.md) records separate random streams and fixed measurement horizons. | Apply the frozen assumptions and paired-stream checks to full system evaluation; **7**. |
| S3 | Reports only from robots in/adjacent to a segment, with missing readings; hidden labels reserved for evaluation | Implemented: [simulator contract](shared_simulator_contract.md) and [module interfaces](module_interfaces.md). The harness separately measures eligibility and eligible-report dropout, and tests ordinary/oracle information boundaries. | Preserve these definitions and visibility boundaries in the estimator and system studies; **4, 7**. |
| M1.1 | Scaled filtering, prediction-only updates for missing observations, and cell risk equal to segment non-free probability | Implemented: [filter](../src/mapf_warehouse/probabilistic/filter.py), [RiskMap](../src/mapf_warehouse/integration/risk_map.py), and [segment mappings](../results/m3_d5_proposal_maps/segment_mappings/). [Drop 4 methods](m1_experiments.md) test the offline first-observation convention against exhaustive paths. | Retain interface tests; task-driven behavior remains in **7**. |
| M1.2 | Learn A, B, and pi from unlabelled logs, shared across segments, with restarts and state ordering | [Drop 4](drop04_acceptance.md) records 55 bounded fits, five restarts per setting, convergence, parameter error and observation-only selection. [Historical sparse fits](m1_sparse_report_revalidation.md) remain nonconverged; new map scores transfer a synthetic-trained model. | Core evaluation complete in **4**. Retain high-noise and sparse-training limitations when writing **8–9**; emission ordering does not prove identifiability. |
| M1.3 | Compare learned/true-parameter filtering, last observation, and stationary baseline under noise and missingness; report accuracy, log-loss, Brier score, calibration | [Drop 4 held-out study](drop04_acceptance.md) compares all four on identical logs across five noise levels, four missing rates and both sparse proposal maps, with five held-out seeds. All 245 jobs completed; metrics, calibration and seed-level comparisons are saved. | Core complete in **4**; broad increasing-benefit hypothesis unsupported. Integrate the scoped findings into **9**; the 30-seed expansion is deferred. |
| M2.1 | Assign oldest task to one of the c nearest idle robots or wait; reward equals negative unfinished-task count | Implemented and exercised in [Drop 5](drop05_acceptance.md): shared-simulator training/evaluation, valid-action masking and unscaled backlog reward. All 330 cases have complete fixed-horizon measurements. | Carry the documented reward timing and completed-only service-time definitions into the paper; **8, 9**. |
| M2.2 | Shared candidate scorer with global/distance/risk/idle features, separate wait output, replay, target network, Double DQN target | Implemented: [DQN](../src/mapf_warehouse/assignment/dqn.py), [Double DQN](../src/mapf_warehouse/assignment/double_dqn.py), [tabular Q](../src/mapf_warehouse/assignment/q_learning.py), and [greedy baselines](../src/mapf_warehouse/assignment/baselines.py). [M2 methods](m2_experiments.md) document the NumPy network, actual final hyperparameters and validation-only corrective cycle. Tests verify greedy evaluation preserves exploration state; all selected neural weights are finite. | Final formal methods account remains for the paper; **8**. |
| M2.3 | Train on a small map, then with the full system; show learning curves and compare policies across load, fleet, congestion | **Bounded core complete:** [Drop 5](drop05_acceptance.md) has nine 1,000-episode runs in the live shared simulator, seven figures and 330 held-out cases against both greedy baselines on all three maps. Every training seed is retained; no held-out tuning. Heavy-load learned-policy superiority is unsupported. | Declare the scope reduction: four robots, one congestion/sensing configuration and two loads; wider fleet/congestion sweeps and proposal-map fine-tuning were not run. Distinguish small-map shared-system training from transfer; **9**. |
| M3.1 | Collision-free CA*, rotating-priority WHCA*, windowed ECBS, and a shared true-distance heuristic | Implemented with explicit variant: [Drop 2](drop02_acceptance.md) corrects goal reservations, shares BFS distances, and adds finite-window ECBS with exact low-level A* and high-level focal selection. All 110 historical CA* cases now return valid solutions; 108 exhaustive small-grid objective comparisons pass. Old [D5 results](m3_d5_proposal_map_benchmark.md) remain historical. | Broader evaluation remains open. Report the terminal-distance objective and exact-low-level variant explicitly; no general lifelong guarantee or exact RHCR replication is claimed; **6, 8**. |
| M3.2 | Replan every h steps or on a new goal; window w; cost 1 + beta times risk | [Drop 2](drop02_acceptance.md) defines finite-window costs and the retained full-trip backend. [Drop 3](drop03_acceptance.md) adds configurable assignment commit intervals, early replanning after deviations/goal changes, ECBS weight and wall limits, with all settings recorded. | Run the matched routing sweeps and report failures/caps under the documented semantics; **6**. |
| M3.3 | Compare planners as fleet grows; sweep w, h, ECBS weight, beta; check against CBS | Bounded evidence: [D5 benchmark](m3_d5_proposal_map_benchmark.md) covers scaling and small CBS references. [Live congestion study](m3_congested_execution_step5.md) omits risk-weighted ECBS for runtime. Higher-beta WHCA* failures are retained. [Drop 6 held-out study](drop06_acceptance.md): 280 live E6 episodes (k = 4/8, both maps, no/M1/oracle risk), 160 one-factor E7 episodes, a static replication of the high-beta failure and 500 E8 CBS-reference instances. All 550 jobs ran; 7 capped episodes are retained. The high-beta failure is explained (finite-window postponement; a lone robot with fixed risk always arrives when beta × risk range < 1). | Core complete in **6**. k ≥ 12 and all 25 scenario files are outside the budget. Integrate into **8–9** with the capped, cycled and conditional-ratio limits. |
| X1 | No-risk, HMM-risk, and true-state oracle comparison on both maps with shared seeds | **Complete:** the [Drop 7 study](drop07_acceptance.md) ran 120 matched held-out episodes (2 maps × 2 loads × 3 conditions × 10 seeds) with verified task/congestion matching, plus 36 focused heavy-load cases. HMM risk cut blocked entries and delays but did not raise throughput detectably; the current-state oracle did not dominate the estimate. | Report as information sensitivity, not an upper bound or the cost of uncertainty; **9**. |
| X2 | Throughput, service time, planning time, delays, deadlocks, collisions, and observation coverage | [Drop 3 metrics](experiment_harness.md) aggregate fixed-period throughput, completed-only service times, backlog, planning, delays, stalls, actual collision checks, coverage and cap outcomes. Hand-calculated fixtures and live pilots verify the definitions. Old CSVs do not retroactively contain these fields. | Report these metrics and their censoring/detour limits in the full study. Operational stalls are not proven deadlocks; **7**. |
| X3 | Test four hypotheses, including estimator benefit, learned assignment benefit, routing trade-offs, and system risk benefit | **Consolidated in the [Drop 9 paper draft](drop09_acceptance.md):** H1–H4 are each not supported as stated, with evidence from [M1](drop04_acceptance.md), [M2](drop05_acceptance.md), [M3](drop06_acceptance.md) and the [system study](drop07_acceptance.md), including failures, censoring and the explained high-`beta` failure. | Proofread and verify every quoted number; **10**. |

## Course deliverables

| ID | Requirement | Current state and acceptance evidence | Completion drop |
|---|---|---|---|
| P1 | Each member implements and understands a different sophisticated AI method | Three separate implementations and named owners exist above. The final account must describe actual work and each person's analysis. | **8, 9** |
| P2 | Detailed, self-contained AAAI-format paper with abstract, motivation, background, related work, formal methods, experiments, conclusion, and references | A full 12-page AAAI-27 draft ([`paper/main.tex`](../paper/main.tex)) builds cleanly with every section; contribution statements await each author's confirmation. See the [Drop 9 record](drop09_acceptance.md). | Final proofreading and release build; **10**. |
| P3 | Code used to produce the results linked from the paper | The paper links the [public repository](https://github.com/adithya7anand/mapf-warehouse); the [README](../README.md) maps each figure and table to its source file and command, and a [fresh-clone check](drop10_acceptance.md) reproduces them. The release tag and push await approval. | **10** |
| P4 | Submit the final paper by December 15, 2026, midnight | Deadline transcribed from the course requirements. Final submission is a separate user action, not completed by creating a Git tag. | **10** |
| P5 | Explain when methods succeed/fail and why, using formal experimental analysis and graphs where appropriate | **Complete:** per-module results, a discussion of where each method succeeds and fails, a proved arrival bound for the high-`beta` failure, five figures and seven tables; [`paper/check_numbers.py`](../paper/check_numbers.py) ties every quoted number to its source. | **9, 10** |

## Authoritative existing evidence

These are accepted sources for the **stated historical experiment**, not proof
that the final experiment plan is finished. Retain their configurations,
failures, and training assumptions when reusing any numbers.

| Evidence family | Saved artifacts | Scope restriction |
|---|---|---|
| M1 baseline/robustness | [baselines](../results/drop3d_baselines/), [robustness](../results/hmm_estimation_robustness_m1_c2/) | Synthetic conditions; distinguish known-parameter filtering from learned filtering. |
| M1 learning/routing | [C3 model and diagnostics](../results/hmm_segment_learning_m1_c3/), [C4 routes](../results/m1_c4_learned_routing/) | Dense synthetic training and static single-route evidence. |
| M1 sparse reports | [small fixture](../results/m1_sparse_report_revalidation/), [proposal maps](../results/m1_sparse_proposal_maps/) | Proposal-map filtering uses the dense-trained C3 model; the sparse fit did not converge. |
| M2 corrected reward | [small-map multiseed](../results/assignment_experiments/m2_d4_multiseed_reward_fix/), [proposal-map transfer](../results/assignment_experiments/m2_d5_proposal_maps_reward_fix/) | Do not combine with pre-correction rewards; many proposal-map episodes are capped. |
| M2 integration | [static-risk comparison](../results/assignment_experiments/m2_d6_integrated_whca_balanced_risk/), [live shared simulation](../results/assignment_experiments/m2_step6_shared_simulation/) | Different sensing/execution settings; live study is on the generated small map. |
| Drop 5 M2 final core | [training and checkpoints](../results/paper/m2/train-v1/), [held-out evidence](../results/paper/m2/e5-v1/), [acceptance](drop05_acceptance.md) | Three training seeds averaged within each of five task seeds; four robots and fixed congestion/sensing. Transfer is not proposal-map training. Conditional service-time means exclude unfinished tasks. |
| M3 planning/execution | [proposal-map benchmark](../results/m3_d5_proposal_maps/), [rolling adapter](../results/m3_d6_integration/), [congestion execution](../results/m3_congested_execution/) | Static snapshots, adapter checks, and dynamic execution are distinct experiments. |
| Drop 2 routing correctness | [110-case recheck](../results/drop02_routing/), [objective regression tests](../tests/test_drop2_routing.py) | Correctness evidence for the updated source; not a final-paper performance comparison. |
| Drop 3 harness validation | [pilots and provenance](../results/paper/drop03/), [acceptance record](drop03_acceptance.md) | Validation seeds and timing/capacity diagnostics; no held-out final evaluation. |
| Integrated system | [Step 7](../results/end_to_end_step7/) | Two-seed integration sample; one capped episode; oracle planner only. |

Smoke directories, incomplete expanded runs, and pre-reward-correction M2
outputs are diagnostic/history only. New final-paper runs must carry a source
revision, frozen configuration, seed split, model/input hashes, per-run status,
and an explicit relationship to the historical runs they supersede.

## Interpretation and historical-status caveats

- The proposal-map patrol study reports roughly **47% accuracy with 3.25-3.90%
  eligible segment-ticks**. The integrated four-robot Step 7 study reports
  **0.63-0.83% eligibility**. These are different traffic patterns; do not
  join the accuracy from one to coverage from the other as a measured causal
  relationship.
- Existing reports contain superseded completion labels, test counts, Windows
  paths, and release-ZIP claims. [Submission inventory](submission_inventory.md)
  helps identify historical evidence but is not a current release certificate.
- Hygiene commit `3a1da4e` does not rerun the saved research experiments.
  Drop 2 corrects goal reservations and changes the rolling `ecbs` backend.
  Older outputs describe the earlier source; keep them separate from the new
  correctness evidence and later matched performance comparisons.
- Real-world calibration and guaranteed learned-policy superiority are not
  submission gates. Reproducible comparisons, honest limitations, and the
  complete final paper are.

Drop 4 validation artifacts and completed held-out results are indexed in
[its acceptance record](drop04_acceptance.md). Patrol sensing is an offline
fixture. Drop 7 measured task-driven coverage directly: 0.62–0.83% of
segment-ticks were eligible for a report in every E9 condition.

Drop 5's core is complete with 330 full measurement windows, 90 matching
decision replays and reports regenerated from archived CSVs/manifests. Its
negative assignment result closes the bounded evaluation requirement, not
the remaining paper, routing/system studies or fresh-clone release check.

Drop 7 is complete; see [its acceptance record](drop07_acceptance.md).
The [frozen design](system_experiments.md) adds paired all-metric reports and
focused risk-location, planner and policy comparisons. Both held-out grids ran
from committed source. Task-driven sensing covered under 1% of segment-ticks.
