# Shared simulator contract

**Version:** 1.0 implementation contract (2026-11-21)  
**Source basis:** proposal plus current M1/M2/M3 code and acceptance records  
**Scope:** hidden segment congestion, sensing, task assignment, rolling route execution, and task reward.

This contract fixes shared simulator tick semantics and preserves M2's per-transition reward, `r_t = -N_unfinished`. Step 3 implements sparse reports when robot positions are supplied, hidden-state movement effects, and deterministic replay. The no-argument `SimulationEnvironment.step()` remains a dense compatibility mode for older standalone M1 experiments; the shared M2 environment uses sparse sensing when passed `simulation=...`.

## State ownership and visibility

- The simulator owns one hidden congestion state per mapped aisle segment. A segment's state is shared by every traversable cell mapped to it. Each segment's HMM process advances once per simulation tick.
- Simulation/evaluation code may inspect true segment states to apply movement effects and score oracle conditions. Assignment policies, M1 filtering, and ordinary M3 planning receive no true state.
- The policy-visible signal is a noisy report (`clear`, `busy`, or `stuck`) or missing. M1 receives only that report or `None` and publishes segment posterior probabilities through `RiskMap`. M3's ordinary route cost uses the M1 posterior: entering a cell costs `1 + beta * rho`, where `rho` is its estimated risk. M2 candidate risk features also use estimates only.
- An oracle run is a separately labeled evaluation condition. Oracle state may be used by the simulator/evaluator to form an oracle planner input, but must not enter the trained policy's observation, action features, replay transitions, or ordinary HMM-risk condition.

## Tick order

At decision time `t`, the environment exposes the current queue, robot positions/availability, and estimated risk to M2. The transition then proceeds:

1. **Choose task action.** If pending work exists, the oldest unassigned task is considered. M2 may assign it to one of the `c` nearest idle robots, or choose `wait`. Busy robots cannot be candidates. If there is no pending task, `wait` is the only action.
2. **Apply assignment.** A task can be assigned once. Assigning changes a robot from idle to busy and sets its pickup and delivery goals. Waiting leaves assignments unchanged.
3. **Charge reward.** Count queued plus in-service tasks after assignment and before movement. Return `-float(count)`. This preserves the current backlog-cost implementation. A task that completes on this transition incurs its final one-tick cost because it was unfinished at reward time. New arrivals are excluded from this transition's reward and start accruing on their next transition. `sojourn_time` remains a measured completion metric in `info`, not a second reward charge.
4. **Advance the hidden process and sense.** Advance each segment's hidden HMM state once, then form the reports available for this tick. The current M1 belief consumes reports before routing. This step follows task action so reports can use robot locations at the start of execution; report timing must remain the same across matched policy conditions.
5. **Plan joint movement.** M3 plans from current robot positions and goals using the current M1 risk snapshot and configured planner/window. Execute one committed movement step. Replan next tick after execution, completion, or a changed goal.
6. **Resolve movement effects.** Apply the true hidden segment's movement rule to each proposed entering move. Free entry succeeds. Congested entry is delayed with probability `q` (a delay means the robot stays for this tick). Blocked entry is rejected and the robot stays. A robot may leave a blocked cell. Delays/rejections consume a tick; task time continues to accrue.
7. **Resolve multi-robot conflicts and task milestones.** Final positions must have no shared vertex and no edge swap. If independent shortest-path proposals conflict, the environment tries a one-step joint WHCA* recovery. At execution, a vertex destination contested by multiple movers is awarded to the lexicographically first robot ID; edge swaps are rejected for both robots; a move into a robot that stays is rejected. These rules run to a conflict-free set of positions. If recovery is unavailable, robots stay safely and the planning failure is recorded; this can still produce a deadlock, which capped runs must report. Mark pickup reached and task complete only after the robot physically reaches the relevant cell. Release a completed robot as idle after the movement step.
8. **Advance clock and sample arrivals.** Increment the tick. If the incremented tick is at or before `arrival_horizon`, sample that tick's Poisson arrival batch and append it to the FIFO queue. These arrivals are visible for the next decision and cannot be assigned in the current transition. Stop generating arrivals after the horizon; continue draining queued and in-service work until all tasks finish.

`TaskAssignmentEnvironment(simulation=...)` now coordinates sensing and movement in this order: it applies the action and reward, advances the hidden state and updates M1 using the current robot positions, plans, executes movement effects/conflict resolution, then samples arrivals. The same master seed is replayed through separately derived task, hidden-state, emission, dropout, and movement streams. DQN and tabular-Q training cap an episode at 300 transitions by default and expose `last_episode_truncated`; callers may choose another positive cap. Evaluation already reports cap hits separately.

## Sparse report rule

A robot is eligible to report a segment if it occupies any traversable cell in that segment or a traversable cell at Manhattan distance 1 from a segment cell. Reports are available only to M1; no eligible robot means `None` and M1 performs a prediction-only update. Apply the configured sensor missing probability to an otherwise eligible report.

The proposal does not define how several nearby robots' reports combine, while the HMM currently accepts one categorical observation per segment per tick. Implementation: permit at most one report per segment per tick. Select the closest eligible robot by Manhattan distance, breaking ties by stable robot ID, then sample its categorical emission and dropout. Advance the hidden state exactly once per segment even when no robot is eligible. M1 receives `None` for an unreported segment and performs a prediction-only update. Store the reporting robot ID only in simulator diagnostics, not in policy features.

## Movement parameters and safety

- `q` is the proposal's congestion-dependent movement-delay probability. The proposal and current acceptance records do not establish a final numeric `q`; it must be an explicit simulator configuration value and included in every result's metadata. Do not silently infer it from HMM transition/emission probabilities.
- A blocked target cell cannot be entered, regardless of planner output. The failed attempt consumes a tick and leaves the robot at its origin. A robot already on a cell that becomes blocked may exit.
- Congestion/blockage is resolved against the destination segment's true state for execution only. Risk-aware plan costs remain based on M1 estimates. The simulator must keep position, vertex, and edge-swap invariants after simultaneous resolution.
- Derive independent deterministic random streams for task arrivals/destinations, hidden state transitions/emissions, sensor dropout, and movement-delay draws from a master seed. Record the master seed and stream derivation in run metadata. Resetting with the same seed must replay task streams, reports, hidden states, and execution outcomes exactly; policy randomness should use its own recorded seed.

## Open choices recorded for implementation

1. Numeric congestion-delay probability `q` and whether it varies by state/intensity.
2. Whether to replace nearest-report selection with a multi-report fusion model. Current code uses the nearest eligible robot for one-observation-per-segment compatibility.
3. Whether to replace the stable-ID vertex arbitration plus WHCA recovery with a joint reservation rule. Current behavior is deterministic and collision-safe but can bias robot IDs and cannot guarantee that every task stream is deadlock-free; report stalled/capped runs.
4. Whether sensor eligibility uses distance to any segment cell (chosen here) or a precomputed aisle sensor footprint. The selected rule is a simple, reproducible interpretation of “in or next to a segment.”
5. Exact oracle comparison semantics. Current plan: oracle is an evaluation-only planner input, separate from M2 operational observations and training data.

## Implementation status

`src/mapf_warehouse/simulation/environment.py`, `simulation/congestion_generator.py`, `simulation/random_seeds.py`, and `assignment/environment.py` implement the shared sensing and execution hooks. Pass the same `Warehouse` instance to `SimulationEnvironment` and `TaskAssignmentEnvironment(simulation=...)`. Use `congestion_delay_probability=q` to configure movement delay; its compatibility default is 0.0, so experiments must set and record the intended nonzero value explicitly. True states remain available on the simulator object for execution/evaluation, while `AssignmentObservation` and `AssignmentDecisionContext` contain estimated risk and public task/robot features only.

The bounded simulator/assignment tests and full regression pass; details are in `docs/shared_simulator_step3_acceptance.md`. Sparse M1 estimation quality, calibration under sparse reports, proposal-map execution behavior, and q sensitivity remain for subsequent plan steps.

## Required invariants and implementation tests

- One hidden transition and at most one M1 update per segment per tick; no report yields missing-observation filtering.
- Only eligible robots produce reports; missingness and report selection replay from the same seed.
- A congested move delays according to configured `q`; a blocked move cannot enter; exit from a blocked origin remains possible.
- Completed tasks require physical pickup and delivery arrival; task assignment is unique; FIFO selection and busy-robot exclusion hold.
- No vertex collisions or edge swaps after movement resolution, including when delays occur.
- Reward on each transition is exactly `-unfinished_count` measured after assignment, before movement; `sojourn_time` is info only.
- Policies receive no hidden-state object/reference. A test should perturb hidden truth while holding policy-visible state fixed and verify the policy input is unchanged.
- Resetting all components with the same master seed reproduces arrivals, reports, hidden trajectory, delays, and metrics.
