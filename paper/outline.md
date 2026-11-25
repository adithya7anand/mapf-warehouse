# Intelligent Warehouse Robots Under Uncertainty

**Status:** Drop 1 content plan, kept for its claim boundaries and evidence
map. The paper itself is [`main.tex`](main.tex): Drop 8 wrote the template and
methods and Drop 9 the experiments, discussion and conclusion (see the
[Drop 9 record](../docs/drop09_acceptance.md)). Release checks are Drop 10 in the
[completion plan](../docs/completion_plan.md).

**Proposed authors and module ownership:** Adithya Anand (probabilistic
estimation), Soham Bagayatkar (learned task assignment), Minseong Kim
(heuristic-search routing). These are proposal responsibilities; the final
contribution statement must describe and confirm actual work.

**Code:** [adithya7anand/mapf-warehouse](https://github.com/adithya7anand/mapf-warehouse).
TODO: add the final release tag/commit and reproduction entry point.

## 1. Abstract

**Owners:** all; finalize after the experiments and conclusion.

TODO: write one short paragraph stating the problem, the three implemented
methods, the simulated evaluation setting, the principal measured findings,
and the main limitation. Do not assert that DQN beats greedy or that risk
estimation increases throughput before the final evidence supports it.

**Inputs:** [proposal](../docs/proposal.pdf),
[evidence inventory](../docs/submission_inventory.md), final experiment tables.

## 2. Introduction

**Owners:** all; Adithya coordinates the system description.

TODO: motivate continuously arriving pickup/delivery tasks, changing aisle
congestion, sparse noisy reports, and the feedback between routing and sensing.
State the research questions for estimation, assignment, routing, and their
integration. Present the contributions as implementation and evaluation of
these methods; do not imply a novel algorithm without a specific demonstrated
change. End with a concise statement of the tested scope.

**Inputs:** [architecture](../docs/architecture.md),
[shared simulator contract](../docs/shared_simulator_contract.md).

## 3. Background and related work

**Owners:** each module owner writes its method background; all edit the
comparison with prior warehouse systems.

TODO: explain HMM filtering and EM, MDPs and Q-learning/DQN, and MAPF with
vertex/edge conflicts, cooperative planning, CBS, and bounded-suboptimal
search. Separate background definitions from the project's implementation.
Compare prior lifelong warehouse MAPF and learned task allocation with this
project's synthetic uncertain congestion and sparse sensing assumptions.

**Citation work:** start from the verified papers listed in
[proposal references](../docs/proposal.pdf). In Drop 8, verify the original
sources and create `references.bib`; cite the official benchmark and each
algorithm actually used. Do not cite an algorithm variant as implemented
when the code only approximates it.

## 4. Problem and implemented system

### 4.1 Formal problem and simulator

**Owners:** all.

TODO: define the grid, obstacles, segment mapping, discrete time, robot state,
task arrivals, hidden congestion process, report eligibility/dropout, and
movement delay/blockage. Give inputs, outputs, reward, and information
boundaries. Explain the operational segment-boundary rule and the order of
events in one simulator step. State how execution resolves conflicts and
which claims apply to planned paths versus committed movement.

**Inputs:** [module interfaces](../docs/module_interfaces.md),
[aisle segmentation](../src/mapf_warehouse/benchmarks/aisle_segments.py),
[simulator](../src/mapf_warehouse/simulation/environment.py),
[assignment/execution environment](../src/mapf_warehouse/assignment/environment.py).

### 4.2 Probabilistic estimation

**Owner:** Adithya.

TODO: give the scaled filtering equations, prediction-only missing-observation
update, risk projection, shared-parameter Baum-Welch procedure, restart
selection, and emission-based state ordering. Explain model training data,
selection criteria, and evaluation-only use of hidden states. Define each
baseline's access to true or learned parameters.

**Inputs:** [M1 handoff](../docs/module1_handoff.md),
[sparse revalidation](../docs/m1_sparse_report_revalidation.md),
[probabilistic implementation](../src/mapf_warehouse/probabilistic/),
[risk map](../src/mapf_warehouse/integration/risk_map.py).

### 4.3 Learned task assignment

**Owner:** Soham.

TODO: define the observation/features, FIFO task and candidate-robot selection,
valid actions, wait action, backlog reward, candidate scorer/wait head,
experience replay, target network, Double-DQN target, and exploration schedule.
Distinguish independent-motion pretraining, shared-simulator training, and
proposal-map transfer. Describe checkpoint selection without using test seeds.

**Inputs:** [assignment implementation](../src/mapf_warehouse/assignment/),
[Drop 5 methods and frozen protocol](../docs/m2_experiments.md),
[Drop 5 acceptance and evidence](../docs/drop05_acceptance.md),
[corrected policy comparisons](../docs/m2_d5_proposal_map_eval.md),
[shared-simulator evaluation](../docs/m2_shared_simulation_step6.md).

Drop 5 supplies three training seeds per learner, 1,000 shared-simulator
episodes per seed, validation-selected checkpoints and saved learning curves.
Use those curves for the final E4 account. Historical independent-motion and
short-training results describe different experiments. Transfer evaluation
does not imply that the policy was trained on the proposal maps.

The completed E5 grid has 330 cases on three maps/two loads, five task seeds,
both greedy rules and all nine trained checkpoints. Its
[tables and figures](../results/paper/m2/e5-v1/report/) support an **unsupported**
heavy-load superiority conclusion for DQN/Double DQN: mean throughput is lower
and backlog higher than both greedy baselines in all three heavy-load settings.
Use the [acceptance record](../docs/drop05_acceptance.md) for conditional
service-time limits, decision diagnostics and the distinction between bootstrap
intervals and five-pair sign-test resolution. No held-out tuning was performed.

### 4.4 Routing and execution

**Owner:** Minseong.

TODO: describe the actual space-time search, heuristic, reservations and
goal occupancy, priority handling, risk/wait costs, planning window and commit
interval, ECBS variant, runtime limits, and fallbacks. Distinguish full-horizon
planning with truncated execution from conflict resolution restricted to a
window. State only guarantees established for the implemented variant and
cost/objective; a small-instance test is not a proof of a general bound.

**Inputs:** [routing implementation](../src/mapf_warehouse/algorithms/),
[Drop 6 methods](../docs/m3_experiments.md),
[Drop 6 acceptance and evidence](../docs/drop06_acceptance.md),
[M3 benchmark](../docs/m3_d5_proposal_map_benchmark.md),
[congested execution](../docs/m3_congested_execution_step5.md).

Drop 6 supplies the matched E6 scaling study, the E7 sweeps, the explained
high-`beta` failure and the E8 CBS references. Its
[tables and figures](../results/paper/m3/heldout-v1/report/) support Figure 5
and Table 2. State the arrival bound only for one robot with fixed risk. Report
the capped episodes, the cycles of the rolling planners on dense windows and
the conditional E8 ratios; the oracle is an information check, not an upper
bound.

## 5. Experimental protocol

**Owners:** all; each owner specifies its module experiment.

TODO: freeze and document maps/scenarios, segment mappings, model sources,
hardware/software, seeds, train/validation/test separation, loads, horizons,
wall-clock and step limits, and parameter-selection procedure. Record changes
from the original runners and identify historical versus final evidence.

TODO: define accuracy, log-loss, Brier/calibration measures, task service and
assignment delay, throughput's observation horizon, backlog, planning runtime,
movement delays, report eligibility/receipt, failure categories, and any
operational stall detector. Do not label a finite no-progress streak as a
proven deadlock. Report censoring and unfinished work; completed-task latency
alone can favor a policy that leaves difficult tasks unfinished.

TODO: specify paired seed-level comparisons and uncertainty intervals. Use
independent episode/seed units for inference; correlated segment-ticks are
not independent replications. State the exact information supplied in each
no-risk, HMM, and oracle condition. A current-state oracle is not an optimal
scheduler or a guarantee of best performance.

The planned Drop 7 main comparison supplies current true-state risk to both
assignment and routing in an explicitly evaluation-only oracle condition.
This is planned work, not the existing planner-only implementation. Keep the
planner-only condition separately labeled if retained as a diagnostic, and do
not interpret either comparison as an upper bound on system performance.

**Inputs:** [experiment plan](../docs/experiment_plan.md),
[current end-to-end experiment](../docs/end_to_end_step7.md), final harness
and frozen configurations from Drops 3-7.

## 6. Results and analysis

**Owners:** Adithya for estimation, Soham for assignment, Minseong for routing;
all for end-to-end results.

TODO: organize around the proposal's four hypotheses. For each, state the
comparison, independent sample count, metric/uncertainty, outcome (supported,
unsupported, or inconclusive), and failure explanation. Show relevant
baselines and retain negative/censored/timeout outcomes. Reserve causal
explanations for supported ablations; label plausible explanations as such.

### Planned figures and tables

| Item | Question/content | Evidence owner and source drop |
|---|---|---|
| Figure 1 | System and information-flow diagram; distinguish estimation from simulator ground truth | All; existing architecture, reconciled in Drops 2-3 |
| Table 1 | Maps, sensing/congestion, training/evaluation settings, limits, seed counts | All; frozen Drop 3-7 configurations |
| Figure 2 | Matched estimator quality under missing/noisy reports, with calibration | Adithya; Drop 4 |
| Figure 3 | Learning diagnostics and quality versus sensing coverage | Adithya; Drop 4 |
| Figure 4 | Tabular/DQN/Double-DQN learning curves and held-out policy comparison | Soham; Drop 5 |
| Figure 5 | Planner success/runtime versus fleet size; selected risk/window sensitivities | Minseong; Drop 6 |
| Table 2 | CBS reference checks, timeouts, and planner failure categories | Minseong; Drops 2 and 6 |
| Figure 6 / Table 3 | Matched system conditions: throughput, completion/backlog, latency, runtime, delays, coverage | All; Drop 7 |
| Table 4 | Hypothesis outcomes, evidence scope, and remaining limitations | All; Drop 9 synthesis |

These are candidates, not a promised page count. Combine panels or move
supporting material as allowed by the course's final format. Every final item
must identify its source artifacts and regeneration command.

**Drop 4 evidence handoff:** [M1 methods](../docs/m1_experiments.md) and
[acceptance record](../docs/drop04_acceptance.md) index the matched estimator,
learning and map-coverage results for Figures 2–3. Use the five-seed E1 core,
its exact last-observation definition and seed-level comparisons. Keep
validation diagnostics separate from held-out scores. Do not present an
ordered but nonconverged EM model as a recovered true model, or patrol coverage
as evidence for task-driven sensing feedback.

## 7. Limitations and failure analysis

**Owners:** all.

The current evidence imposes the following draft claim boundaries; reconcile
them with the final experiments rather than silently deleting them:

- DQN/Double-DQN superiority over greedy has not been established. Existing
  transfer results must not be described as training in the full system.
- Sparse observations and failed bounded Baum-Welch fits limit conclusions
  about the learned estimator; dense synthetic training and sparse evaluation
  are different settings. Synthetic calibration does not establish real
  sensor calibration.
- The existing oracle is planner-only: assignment still uses estimated risk.
  It cannot establish the entire system's cost of uncertainty. If a broader
  oracle is added later, describe it as a separate evaluation-only condition.
- Existing end-to-end results use a small, short-arrival sample with a capped
  episode. They demonstrate integration without establishing sustained-load
  throughput or general statistical superiority.
- Routing timeouts, higher-risk WHCA* failures, execution conflict prevention,
  and any supported-configuration restrictions belong in the results and
  limitations, not only in repository notes. Drop 6 explains the higher-risk
  failures (finite-window postponement, shared by windowed ECBS) and records
  7 capped live episodes and rolling-planner cycles on dense windows.
- Real warehouse trials and the coupled-HMM stretch goal are outside the
  planned submission scope.

## 8. Conclusion

**Owners:** all.

TODO: summarize what the final experiments establish, what remains unresolved,
and what each AI method taught the team about the problem. State a bounded
future-work agenda without claiming deployment readiness or introducing new
results here.

## 9. Contributions and reproducibility

**Owners:** all confirm their own statements; Adithya coordinates packaging.

TODO: describe actual implementation, experimentation, analysis, and writing
contributions. Include the public code link, final release tag/commit, setup
and reproduction entry point, model/data provenance, and the figure/table
artifact mapping. Follow any course requirements on disclosure and authorship
after checking them; do not invent them.

## 10. References and final checks

TODO: verify bibliography metadata and that all cited methods, benchmark
sources, and related work are represented. Use the official AAAI template in
Drop 8 and verify the rendered PDF in Drops 9-10.

- [ ] All `TODO` markers resolved and every member's section reviewed.
- [ ] Every numerical claim traceable to frozen artifacts.
- [ ] Oracle scope, censoring, failure counts, and independent sample counts explicit.
- [ ] Implemented method names and guarantees match the code.
- [ ] References verified; no unsupported positive hypothesis claims.
- [ ] Code link and release accessible; clean-checkout reproduction completed.
- [ ] Final PDF compiled and visually checked in the required format.

## Drop 7 system evidence handoff

Use the [E9 methods](../docs/system_experiments.md) and
[acceptance record](../docs/drop07_acceptance.md) for the system comparison.
The primary 120-case grid supplies the planned main figure and all-metric table;
the 36-case focused grid retains all DQN training repeats and compares risk
location, planner and assignment policy on heavy load. Both held-out grids
ran from committed source `ed5b3bf`; see the acceptance record for outcomes.
Do not cite validation pilot differences as held-out system benefits or
interpret an oracle heuristic as an upper bound.
