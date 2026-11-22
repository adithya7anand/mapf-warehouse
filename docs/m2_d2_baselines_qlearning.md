# M2-D2 — Greedy baselines and tabular Q-learning

**Status:** complete for the small-map baseline scope.

## Implementation

- `AssignmentPolicy.select_action(context, explore=False)` is shared by all policies. `AssignmentDecisionContext` contains the same policy-visible observation, candidate feature rows, and valid action mask for every policy.
- `NearestRobotGreedy` chooses minimum pickup path distance with stable robot-ID tie breaking. `RiskAwareGreedy` minimizes distance plus configured weight times the candidate’s estimated pickup-path risk sum.
- `TabularQLearning` uses a discretized workload/time/estimated-risk global state key and candidate-specific action keys. It uses masked epsilon-greedy action selection and Q-learning TD updates; `train_episode` receives only `TaskAssignmentEnvironment` observations and rewards. `evaluate_policy_episode` runs deterministic seeded evaluation through the same policy interface.
- `examples/run_assignment_demo.py` trains 100 Q-learning episodes on the generated 6x6 map and evaluates all policies on seeds 101–103. It uses zero risk input, so nearest and risk-aware greedy coincide in this demo; it does not claim a risk-aware advantage.

## Evidence

- Focused assignment tests: **17 passed**.
- Full regression after D2: **213 passed**.
- Scoped Ruff on assignment, simulation, assignment tests, and demo: **passed**.
- Demo output (mean across three matched evaluation seeds):

  | Policy | Mean reward | Mean completed |
  |---|---:|---:|
  | Nearest robot | -482.67 | 11.33 |
  | Risk-aware greedy, zero risk input | -482.67 | 11.33 |
  | Tabular Q | -509.33 | 11.33 |

These are smoke/demo results from three evaluation seeds, not a policy comparison or learning-performance claim. No experiment artifacts were generated. Hidden congestion is unavailable in the decision context; only the caller-supplied estimated risk feature is used.
