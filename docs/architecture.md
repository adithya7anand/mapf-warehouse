# Project architecture

The system couples task assignment and route execution through a shared
time-stepped warehouse. Simulator ground truth controls congestion and movement
effects; operational policies receive observations and the estimated risk map.

```mermaid
flowchart LR
    T[Poisson task arrivals] --> M2[Module 2 assignment environment]
    P[Robot positions] --> SIM[Shared simulator]
    H[Hidden segment congestion] --> SIM
    SIM -->|noisy, missing proximity reports| M1[Module 1 HMM / RiskMap]
    M1 -->|estimated cell risk| M2
    M2 -->|candidate action / task target| M3[Module 3 rolling planner]
    M3 -->|committed movement| SIM
    SIM -->|completion, delay, blockage, conflicts| M2
    H -. oracle risk, oracle conditions only .-> M3
    H -. oracle risk, oracle_system only .-> M2
```

## Modules

- **M1 — Probabilistic estimation:** a discrete HMM filters `CLEAR`, `BUSY`,
  `STUCK`, or missing reports per aisle segment. `RiskMap.risk(position)`
  projects the current posterior onto cells. The learned C3 model is stored at
  `results/hmm_segment_learning_m1_c3/learned_model.json`.
- **M2 — Task assignment:** Poisson arrivals create pickup/delivery jobs. The
  oldest queued task is offered to up to `candidate_count` nearest idle robots,
  or the policy can wait. `TaskAssignmentEnvironment.step` applies the selected
  action, advances execution, samples arrivals, and returns backlog reward
  `-unfinished_task_count` with measurement fields in `info`.
- **M3 — Routing:** A* supplies distances and task legs; rolling WHCA* or ECBS
  plans multi-agent windows. Risk is an optional cost over entered cells. The
  simulator's movement resolver handles hidden delay/blockage and guarantees
  distinct final robot positions.

## Information boundaries

`SimulationEnvironment` owns hidden state and sensor generation. `AssignmentObservation`
and `AssignmentDecisionContext` contain task/robot features and risk estimates,
not hidden congestion labels. The execution layer may read true state to block
or delay movement. Two oracle experiment conditions pass the true state as risk:
`oracle_planner` to the planner cost callback only, and `oracle_system`
(the E9 oracle) to both the planner and the assignment policy's risk input.
No other condition passes true state to assignment policy input or replay.

The working implementation and public contracts are detailed in
[`module_interfaces.md`](module_interfaces.md). Current evidence and limits
are indexed in [`submission_inventory.md`](submission_inventory.md).
