# M3 routing experiments (Drop 6: E6–E8)

**Owner:** Minseong Kim (module); prepared 2026-11-24 on `submission-drops`.
**Status:** complete. The frozen configuration ran from clean source
`2e2f82c` on 2026-11-25: 550 held-out jobs, 543 completed and 7 live episodes
capped. Results, figures and limits are in the
[acceptance record](drop06_acceptance.md).

The `m3` command runs three studies on the planners corrected in
[Drop 2](drop02_acceptance.md). Source: `src/mapf_warehouse/experiments/m3_*.py`.

| Study | Question | Unit of inference |
|---|---|---|
| E6 | How do CA\*, rolling WHCA\* and rolling windowed ECBS compare with 4 and 8 robots under live hidden congestion, with and without the live M1 risk estimate? | One proposal-map instance: map, scenario file and congestion seed |
| E7 | How do window `w`, commit interval `h`, ECBS weight and risk weight `beta` change cost, runtime and failures? Why did rolling WHCA\* return no solution at `beta = 5`? | The same instance (live sweeps); one historical two-robot instance (static replication) |
| E8 | How far from the CBS optimum are the planners on small instances with 2–6 robots? | One small map window and fleet size |

## Commands

```bash
uv run python -m mapf_warehouse.experiments m3 --smoke --plot

# Validation pilot on the final code (already run as pilot-v2; use a new directory to repeat it)
uv run python -m mapf_warehouse.experiments m3 \
  --config configs/experiments/m3_pilot.json \
  --output results/paper/m3/my-pilot --budget-seconds 900 --plot

# Held-out study (completed as heldout-v1; use a new output directory to rerun).
# It needs committed source and configuration. caffeinate (macOS) keeps the
# machine awake, because the wall-clock timers count sleep time.
caffeinate -i uv run python -m mapf_warehouse.experiments m3 \
  --config configs/experiments/m3_study.json --purpose final \
  --output results/paper/m3/heldout-v1 --plot

# Tables and figures again from the saved CSV files and manifest
uv run python -m mapf_warehouse.experiments m3 --stage report \
  --output results/paper/m3/heldout-v1
```

Final mode refuses uncommitted source or inputs, a configuration that does
not exactly match a committed JSON file, and seeds outside the protocol's
held-out list. `--resume` continues an interrupted study only with identical
source hashes, inputs, software and configuration. `--budget-seconds`
overrides the configured cap without changing the checked configuration. As
in the shared harness, a larger explicit cap on resume runs the jobs left as
`not_run_budget`. An interrupted job is charged its full time allowance.

## Shared live execution (E6 and the E7 sweeps)

**Instances.** An instance with k robots uses the first k rows of one MovingAI
`random` scenario file whose start and goal are passable and connected and do
not repeat an earlier start or goal. The 4-robot instance is a prefix of the
8-robot instance. This is the selection used by the historical D5 benchmark.

**Congestion and sensing.** Each instance pairs one scenario file with one
congestion seed. The hidden segment process uses the default generating HMM.
It runs 20 warm-up ticks before the robots move, so they start under a
nearly stationary congestion state (about 45% free, 36% congested, 19%
blocked). At each tick the simulator advances every segment, collects
reports from robots within Manhattan distance 1 of a segment (10% dropout),
and updates the M1 filter. The filter uses the learned M1-C3 model, as in
Drops 3 and 5. Planners then see the updated estimate.

**Execution.** Robots execute the shared simulator's rules
(`TaskAssignmentEnvironment`). Entry into a hidden `BLOCKED` cell is
rejected. Entry into a `CONGESTED` cell is delayed with probability 0.2.
Swaps and contested cells keep the losing robots in place. A remaining
collision raises an error. A unit test compares the two resolvers on 200
random cases.

**Replanning.** A planner returns `h + 1` positions per robot. Robots use at
most `h` of these moves. The runner replans earlier when any robot is not at
its planned cell, as in the shared environment. If the planner returns no
plan, every robot waits for that tick. A planning call that exceeds 5 seconds
ends the episode as `planning_timeout`.

**Success and cost.** An episode is `complete` when all robots are at their
goals at the same tick. The limit is 1,000 ticks after warm-up (`step_cap`).
A robot's arrival time is its last entry to its goal. The sum of costs (SOC)
is the total of these arrival times, the cost definition that CBS optimizes.
The free-flow bound is the sum of single-robot BFS distances. It ignores
congestion and other robots.

**Stall diagnostic.** A robot that is not at its goal makes progress when it
reaches a new smallest BFS distance to its goal. A robot stalls after 20 ticks
without progress. A stall event starts when two or more robots stall at the
same time. This diagnostic does not prove deadlock. A long valid detour or a
wait for congestion to clear can also trigger it.

| Planner | Implementation | Risk use |
|---|---|---|
| CA\* | Input-order prioritized planning with the Drop 2 goal reservations. It plans full trips from the observed positions, and the runner checks the whole plan for conflicts. | None (risk-blind; wait cost equals move cost) |
| WHCA\* | `plan_whca_window(planner="whca_star")`. The first priority rotates every tick. It returns the cheapest path that reaches the goal inside the window. If no such path exists, it minimizes window cost plus BFS distance at the window end. | Step cost `1 + beta * risk + eta * [wait]` |
| Windowed ECBS | `plan_whca_window(planner="ecbs")`. It uses the Drop 2 finite-window objective, high-level focal weight 1.5, exact low-level search and a 25-node cap. A capped search counts as a planner failure. | Same step cost; waiting at the goal is free |

Risk is a current-state snapshot. It is constant inside one planning call.
The two E6 risk conditions use the system-study routing settings
(`w=8, h=1, beta=0.3, eta=1.3`). `no_risk` sets every risk to 0.
`hmm_risk` uses the live M1 estimate. CA\* runs once per instance because
it is risk-blind. Matched runs share the hidden-state sequence. The runner
records digests every 50 ticks, and the report checks that they agree.
Sensor reports and delay draws can differ because robots take different
routes.

## E6: scaling

E6 runs both maps × k ∈ {4, 8} × 10 instances × seven planner/condition
pairs, for **280 episodes**. The pairs are CA\* plus WHCA\* and windowed ECBS
under `no_risk`, `hmm_risk` and `oracle_risk`. `oracle_risk` gives the planner
the current true state (1 for a congested or blocked cell, 0 for a free cell).
It shows sensitivity to information. It is not an upper bound, because it
knows nothing about future states. Final instances use scenario files 1–10
paired with held-out seeds 20000–20009. The pilot uses scenario file 21 and
seed 9000.

The report gives per-cell success, SOC, SOC divided by the free-flow bound,
mean and 95th-percentile (nearest-rank) planning time per call, planner failures, delays,
blocked attempts, prevented conflicts, stalls and occupancy of non-free cells.
Paired comparisons (difference, bootstrap 95% interval, exact sign test) use
instances as units: 10 per map and fleet, and 20 for both maps together. A
comparison needs both runs to be complete, for every metric: counts such as
blocked attempts grow with the length of a capped run. If either run is capped
or failed, the comparison is shown as incomplete and lists the units. Summary
means also use completed runs; failure counts and the longest no-progress
streak use all runs. Ten
contrasts × six metrics × several scopes are reported without multiple-
comparison adjustment; treat them as descriptive.

## E7: parameter sweeps and the static-risk failure

**Live sweeps.** E7 varies one factor at a time from the E6 default, with k = 8,
`hmm_risk` and the first five instances of each map (**160 episodes**). The
factors are `w ∈ {4, 16}`, `h ∈ {2, 4}`, ECBS weight `∈ {1.1, 1.2}` (ECBS
only) and `beta ∈ {1, 2, 5}`. The E6 `hmm_risk` run is the shared reference
(`w=8, h=1`, weight 1.5, `beta=0.3`). The E6 `no_risk` run is `beta = 0`,
because a zero risk field and a zero weight give identical decisions.
Interpret the changes descriptively: there are 10 paired units, and the
tests are not adjusted for multiple comparisons.

**Static replication.** The historical D5-C4 runs used two robots, one
instance from each of scenario files 1–5, a constant segment-HMM risk
snapshot (`segment_risk_c2/segment_hmm_*.csv`), `w=8`, `h=4`, ECBS weight
1.2, priority 0 at every call and no wait penalty. Their runner reported
"no solution" when a joint configuration repeated. E7 repeats this on the
corrected code for WHCA\*, windowed ECBS and the retained full-trip ECBS.
It uses `beta ∈ {0, 1, 2, 5}` and wait penalty `eta ∈ {0, 1.3}`. Full-trip
ECBS supports only `eta = 0`. The replay has no congestion, so it is
deterministic. A repeated controller state (positions, plus the priority index
for WHCA\*) is therefore a **proven cycle of that controller**. It does not
prove that the instance has no solution. For each cycle, the report records
whether the last call kept every robot still (`all_wait`), moved robots
(`moved`) or failed (`planner_failure`). It also replays each stuck robot
alone from its stuck cell, with and without risk. If the robot cycles alone
with risk and arrives alone without it, the risk costs alone are enough to
cause the cycle. The other robot is not needed.

### Why a finite window can postpone risk without limit

Consider one robot, risk `rho` that does not change over time, values in
`[rho_min, rho_max]`, window `w`, commit interval `h ≤ w`, risk weight `beta`
and wait penalty `eta`. The window objective is the sum of the step costs
inside the window plus the BFS distance `d` from the window end to the goal.
A move into cell `v` costs `1 + beta*rho(v)`. A wait costs
`1 + beta*rho + eta`, except that waiting at the goal is free. The terminal
distance has no risk term: risk after the window costs nothing.

**Arrival bound.** If `beta * (rho_max - rho_min) < 1`, the rolling robot
reaches its goal, for every `h ≤ w` and every `eta ≥ 0`. Let `V(x)` be the
optimal window cost from cell `x`. Let `delta = 1 - beta*(rho_max - rho_min)`.
After the robot executes the first step of an optimal window, the rest of that
window plus one more step is a candidate window. The extra step is a free goal
wait if the window already reached the goal. Otherwise it is a step toward the
goal: it costs `1 + beta*rho` and reduces `d` by 1. The executed first step
cost at least `1 + beta*rho_min`. So `V` falls by at least `delta` (or by at
least 1) at each executed step. `V` cannot become negative, so the robot
reaches its goal within `V(start) / delta` steps. At the goal, staying costs
nothing, so the robot stays. This is the usual receding-horizon argument: the
terminal cost must fall by at least the stage cost along some move. Here that
holds because one step of extra risk costs less than the one unit of distance
that it removes.

WHCA\* differs in one detail: if any path reaches the goal inside the window,
WHCA\* returns the cheapest such path, even when a path that ends elsewhere
costs less. Once WHCA\* is in this mode, it stays in it, and its plan cost
falls by at least 1 for each step. Before that, the argument above applies.
The bound therefore holds for both planners. A randomized unit test checks
it on 80 grids for each planner, with random `h`, `w`, `eta` and risk.

**First-wait bound.** If `beta * (rho_max - rho(u)) < 1 + eta`, an optimal
window from a non-goal cell `u` does not start with a wait. Remove the first
wait and add one step at the end. This saves `1 + beta*rho(u) + eta` and adds
at most `beta*rho_max`. This bound explains why a wait penalty changes the
form of the failure. It does not explain why the failure occurs. With
`eta = 1.3`, waiting costs more, so the robot moves back and forth among cheap
cells. Its plans also keep the risky crossing in the part of the window that
it never executes. The arrival bound does not depend on `eta`.

**Scope.** The bounds cover one robot with fixed risk. Reservations from other
robots, and risk that changes between calls, are outside their scope. They
are sufficient conditions: a run outside them can still succeed. Full-trip
planning has no free terminal term. It must eventually pay for every risky
cell on its route, so this postponement does not apply to it.

**Predictions for E7.** In the D5 snapshots, `rho_max - rho_min` is about
0.96. The arrival bound therefore holds for `beta ≤ 1` and does not hold for
`beta ∈ {2, 5}`. At the system default `beta = 0.3`,
`beta * (rho_max - rho_min) ≤ 0.3` for any risk in [0, 1]. Live risk changes
at every tick, so the bound gives no guarantee there. It only shows that
`beta ≥ 1` allows postponement even when risk is fixed. Pilot v1
(scenarios 21–22) matched the
static predictions. All 32 window runs inside the bound completed, and 30 of
the 32 window runs outside it cycled. With `eta = 0` the cycles kept the
robots still. With `eta = 1.3` they moved robots. All 16 full-trip ECBS runs
completed.

## E8: suboptimality against CBS

Each held-out seed and window index (five per seed) cuts a seeded 12 × 24
window from each proposal map. Only the window's largest 4-connected component
stays passable. The window gets six unique starts and six unique goals.
Instances with k ∈ {2, …, 6} use the first k pairs, so the geometry is fixed
while k grows. This gives **500 instances** (2 maps × 10 seeds × 5 windows ×
5 fleets).

| Planner | Settings |
|---|---|
| CBS (reference) | Optimal for SOC. Cap of 5,000 high-level nodes and 20 seconds. |
| CA\* | One-shot, input order |
| Full-trip ECBS | Weights 1.1, 1.2 and 1.5, same caps as CBS. Weight is a proven bound on SOC/optimum. |
| Rolling WHCA\* / windowed ECBS | `w = 8`, `h = 1`, `beta = eta = 0` (window SOC objective), ECBS weight 1.5, 25-node cap, 300 ticks, deterministic replay |

The ratio SOC / CBS SOC is reported only when CBS returns a solution. CBS
here has no symmetry reasoning. In the pilot it could not solve some narrow
corridor cases even with 100,000 nodes, although every pair of those robots
was solvable alone. Such instances are **reference unavailable**; they are
not counted as infeasible. The report also gives the share of solved
instances where robots must interact (CBS SOC above the free-flow bound).
Two invariants are checked: no ratio is below 1, and full-trip ECBS never
exceeds its weight. A unit test compares CBS with an exhaustive joint-state
search on small grids.

## Seeds, pilot and budget

| Use | Seeds / inputs |
|---|---|
| Pilot (validation) | Seed 9000 with scenario file 21 (E6/E7); static scenarios 21–22; E8 seeds 9000–9002 with two windows each |
| Held-out | Seeds 20000–20009 paired with scenario files 1–10 (E6); first five pairs (E7 sweeps); seeds 20000–20009 × five windows (E8) |
| Historical replication | D5 scenario files 1–5 with the saved D5 risk snapshots |

Pilot v1 (`results/paper/m3/pilot-v1`) ran an earlier version of the code
without `oracle_risk` and without the lone-robot replay. Its static table
keeps the earlier field names. Pilot v2 (`pilot-v2`) ran the final code. The
validation work chose the E8 window size (12 × 24). Denser 8 × 16 and
10 × 16 windows left more instances without a CBS reference and did not
change the gap pattern. No held-out result is used to change a setting. The
pilot timing and budget are in the [acceptance record](drop06_acceptance.md).

## Interpretation limits

- E6/E7 are one-shot instances, not lifelong task streams. Drop 7 evaluates
  the planners inside the full system.
- Runtimes are for this Python code on one machine. WHCA\* recomputes a BFS
  distance map for each robot in each call. ECBS reuses one neighbour table
  for each call. Implementation details therefore affect the runtime ranking.
- Risk is constant within one planning call. Under sparse sensing, most
  segments keep a risk near the prior, so `hmm_risk` gives information mainly
  near the robots.
- The E7 sweeps change one factor at a time with 10 paired units. They do
  not estimate interactions between factors.
- E8 windows have dead ends that a full map does not have. Its ratios depend
  on CBS solving the instance.
