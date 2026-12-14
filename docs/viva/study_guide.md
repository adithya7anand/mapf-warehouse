# MAPF Warehouse: complete study guide

This guide explains the whole project from scratch: the problem, the
simulator, the three modules, every algorithm, the code, the experiments,
the results and how to present them. It is written so that you can answer
questions from the professor and from PhD students using this guide alone.

**Sources.** Paper draft `paper/main.tex`, proposal `docs/proposal.pdf`,
course brief `Project_description`, poster `poster/`, and the source code at
commit `7d4a94e` (30 November 2026). Numbers come from the paper unless a
line says **(my calculation)**. Those are quick checks computed from the
simulator's own matrices; they are not paper results, so present them as
your own reasoning.

## How to use this guide

1. Read Part A once. It gives the whole picture.
2. Read Parts B, C and D, one per module. Each part goes from intuition to
   mathematics to code.
3. Read Part E for the simulator, the experiment harness and the statistics.
4. Read Parts F, G and H for the criteria, the results and the verdicts.
   Learn the numbers in the "Numbers to know" box.
5. Use Part J to plan what you say. Use Part K to practise answers aloud.
6. Use Part L when you get a question that you cannot answer.

## Contents

- Part A. The project in plain words
- Part B. Module 1 (M1): congestion estimation with an HMM (Adithya)
- Part C. Module 2 (M2): task assignment with reinforcement learning (Soham)
- Part D. Module 3 (M3): multi-robot routing with heuristic search (Minseong)
- Part E. Shared simulator, experiment harness and statistics
- Part F. The criteria: how success is judged
- Part G. Results, study by study (E1 to E9)
- Part H. Verdicts, lessons, limitations and next steps
- Part I. Code map of the whole repository
- Part J. The presentation: what to say
- Part K. Question bank with answers
- Part L. How to answer when you are not sure

---

## Part A. The project in plain words

### A1. The story in five sentences

1. Warehouse robots must make three decisions at every time step (tick):
   how congested each aisle is, which robot takes each new task, and how all
   robots move without collisions.
2. Congestion is hidden. Robots see it only through noisy reports from
   aisles right next to them, and some reports get lost.
3. We built one shared simulator and gave each decision to one person and
   one family of AI methods: probabilistic inference (Adithya, M1),
   reinforcement learning (Soham, M2) and heuristic search (Minseong, M3).
4. We tested four hypotheses from the proposal. Each method had to beat a
   simple baseline on held-out random seeds.
5. None of the four hypotheses held as stated. For each failure we found the
   reason: usually with a test, and for one routing failure with a proof.

**The one-sentence lesson:** a method helped when it acted on information
that was present and relevant to the decision; it failed when its objective
or its data left out something important.

### A2. The problem, formally

This is the course brief's "describe the problem formally" requirement.

- **Graph.** G = (V, E) is the 4-neighbour graph of free warehouse cells.
  Shelves are obstacles and are not in V. Time is discrete (ticks).
- **Segments.** A mapping s: V → S puts every free cell into exactly one
  aisle segment. All cells of one segment share one congestion state.
- **Robots.** k robots at distinct cells x_i(t). Each robot carries at most
  one task.
- **Tasks.** A task is j = (a_j, p_j, d_j): arrival tick, pickup cell,
  delivery cell. At each arrival tick, N_t ~ Poisson(λ) tasks arrive. Tasks
  wait in a first-in-first-out (FIFO) queue. A robot must physically visit
  the pickup cell and then the delivery cell.
- **Hidden congestion.** Z_{s,t} ∈ {Free, Congested, Blocked} follows a
  Markov chain with initial distribution π and transition matrix A.
- **Reports.** Y_{s,t} ∈ {clear, busy, stuck} is drawn from the emission
  matrix B, but only when a robot is close enough; 10% of reports drop.
  Otherwise the report is missing.
- **Execution.** Entering a blocked cell fails. Entering a congested cell is
  delayed with probability q = 0.2.

**Inputs:** map, segment mapping, robot starts, arrival rate and horizon,
congestion and sensor parameters, a learned risk model, a policy, a planner
and its parameters, and random seeds.

**Outputs per tick:** a risk map ρ_t, an assignment (or Wait), and
collision-free movement for every robot. Logged outputs: executed positions,
assignments, completed tasks and per-tick and per-task measurements. M1 also
outputs learned A, B and π (offline).

**Data.** Two maps from the MovingAI MAPF benchmark (Stern et al. 2019) and
a 6×6 generated map for RL training. Tasks, congestion and reports are
synthetic, because real warehouse congestion data are not public. The
simulator logs the true hidden states, but uses them only to generate
reports and movement effects, and for evaluation.

**Why it is interesting.** The three decisions form a feedback loop.
Assignment decides where robots go. Where robots are decides which aisles
get observed. What gets observed decides the risk that assignment and
routing use. Most MAPF work assumes a fully known, deterministic world; here
the controller sees only a probabilistic estimate.

### A3. The simulated world, step by step

**Step 1. Map to graph.** The two maps are MovingAI warehouse layouts.
`src/mapf_warehouse/benchmarks/movingai.py` reads the `.map` files.
`src/mapf_warehouse/models/warehouse.py` stores a `Warehouse(rows, cols,
obstacles)`. Its `get_neighbors()` returns the valid cells up, down, left
and right.

| | Map 1: `warehouse-10-20-10-2-1` | Map 2: `warehouse-10-20-10-2-2` |
|---|---|---|
| Size (columns × rows) | 161 × 63 | 170 × 84 |
| Free cells | 5,699 | 9,776 |
| Obstacle cells | 4,444 | 4,504 |
| Segments | 1,201 (21 horizontal, 1,180 vertical) | 1,402 (42 horizontal, 1,360 vertical) |
| Segment size min / median / max | 2 / 2 / 159 | 2 / 2 / 168 |

The RL training map is a separate 6×6 grid with a 2×2 obstacle in the
centre and 4 robots.

**Step 2. Cut the map into segments.** Rule (file
`results/m3_d5_proposal_maps/segment_mappings/segment_mapping_summary.txt`,
code `src/mapf_warehouse/benchmarks/aisle_segments.py`): each free cell joins
its longer uninterrupted horizontal or vertical run of free cells; ties go
horizontal; runs split at obstacles and axis changes. Every free cell is in
exactly one segment, and no segment has a single cell. Most segments are
short vertical pieces (median 2 cells); a few long horizontal runs are the
main corridors (up to 159 and 168 cells). Segments are our operational
partition, not real sensor zones.

**Step 3. Hidden congestion.** Each segment has a hidden state that takes
one Markov step per tick
(`src/mapf_warehouse/simulation/congestion_generator.py`, method
`advance()`; first call samples π, later calls sample a row of A).

```
Transition A (row = now, column = next)    Emission B (row = state, column = report)
            Free  Cong  Block                         clear  busy  stuck
Free        0.80  0.17  0.03                Free      0.85   0.12  0.03
Congested   0.20  0.65  0.15                Congested 0.15   0.70  0.15
Blocked     0.10  0.25  0.65                Blocked   0.05   0.15  0.80

Initial distribution π = (0.70, 0.20, 0.10)
```

The code calls these "illustrative" parameters (`probabilistic/hmm.py`,
`HMMModel` defaults). They are not measured from a real warehouse.

Facts about this chain **(my calculation)**:
- Long run: a segment is free 45.2%, congested 35.6% and blocked 19.2% of
  the time. So a segment with no information has risk about 0.55.
- Average length of a spell: free 5.0 ticks, congested 2.9, blocked 2.9.
- The second eigenvalue of A is 0.67. Information about the current state
  halves about every 1.7 ticks. After 10 ticks, the current state predicts
  almost nothing: P(free in 10 ticks | free now) = 0.46 and
  P(free in 10 ticks | blocked now) = 0.44.

Congestion does **not** depend on the robots. The robots change only which
segments get observed. This is a deliberate modelling choice and a stated
limitation.

**Step 4. Reports.** Every tick,
`src/mapf_warehouse/simulation/environment.py` method `step()` does this
for **every** segment:
1. Advance the hidden state once.
2. Find eligible robots: a robot is eligible if its Manhattan distance to
   any cell of the segment is at most 1 (inside the segment or next to it).
3. Pick the nearest eligible robot; ties are broken by robot ID (the code
   sorts (distance, robot ID) pairs).
4. If there is a reporter, `report()` applies dropout first (probability
   m = 0.1 of a missing report), then samples the report from row Z of B.
5. Call `risk_map.update(cell, report)`. A missing report is `None`, and the
   filter then does only its predict step.

So every segment's belief moves every tick, even when nobody observes it.
Eligibility (is a robot near?) and dropout (did the report arrive?) are
measured separately.

**Step 5. Movement.** Each robot proposes "wait" or "move to a neighbour".
Then:
1. Entering a blocked cell fails (a "blocked entry attempt").
2. Entering a congested cell is delayed with probability q = 0.2 (a
   "congestion delay"). q is a simulator parameter, not an HMM parameter.
3. A robot may leave a cell that has become blocked.
4. Conflicts are resolved: swaps are rejected (both robots stay); when two
   robots aim at one cell, the lower robot ID enters; moves into a
   stationary robot are rejected; this repeats until the proposals are
   consistent. (The paper lists these in a different order; the outcome
   rules are the same.)
5. Pickups and deliveries count only at the executed positions.

Prevented conflicts ("execution conflicts") and committed collisions are
counted separately. A committed collision would raise an error; none
happened. Safe conflict resolution does not guarantee progress.

**Step 6. Tasks.** At each tick, N_t ~ Poisson(λ) tasks arrive. Pickup and
delivery are distinct reachable cells, sampled from a connected component
weighted by its number of ordered cell pairs. This is a synthetic workload,
not real order data.

**The visibility rule (say this clearly).** The hidden state is used by the
simulator (to make reports and apply delays) and by the evaluator (to score,
and to build the explicitly labelled "oracle" condition). The controller
never reads it in normal runs. `simulation/environment.py` documents
`hidden_state_at()` as "ground truth to simulator execution and evaluation
only".

### A4. One tick of the full system

```
Hidden congestion ──► reports (only near robots) ──► M1 HMM filter ──► risk ρ
                                                                         │
             task queue ──► M2 assignment ◄──────────────────────────────┤
                                 │ goals                                 │
                                 ▼                                       │
                        M3 rolling planner ◄─────────────────────────────┘
                                 │ proposed moves
                                 ▼
Hidden congestion ──► execution (blocked: fail; congested: 20% delay) ──► new positions

Oracle (evaluation only): replace ρ with the true current state (1 if not free, else 0).
```

The order inside one transition (paper, Algorithm 1):

1. Build the policy context from the queue, the robots and the current risk.
2. Assign the oldest task to a valid robot, or Wait.
3. Record the reward r_t = −U_t, where U_t is the number of unfinished tasks
   (queued plus in service).
4. Advance the clock and every hidden segment chain once.
5. Generate eligible noisy reports and update the M1 beliefs.
6. Replan from the observed positions and current goals, if needed.
7. Propose the next committed move for each robot, or stay if planning
   fails.
8. Apply hidden blocking and delays; resolve movement conflicts.
9. Update positions, pickup/delivery milestones and idle status.
10. Sample this tick's new arrivals (inside the arrival horizon).
11. Record reward, task, sensing, planning and execution metrics.

**Timing detail.** Assignment uses the belief available at decision time.
Routing uses the new belief after that tick's sensing update.

**Fair comparison.** Task generation, hidden transitions, emissions, dropout
and movement delays use separate random streams. The policy has its own
seed. So a different policy cannot change the task or congestion sequence.
Trace hashes check this. Sensor reports can still differ between conditions,
because the robots stand in different places.

### A5. Modules and owners

| Module | Question it answers | Methods | Baselines | Owner |
|---|---|---|---|---|
| M1 Estimation | How congested is each aisle now? | HMM forward filter; Baum–Welch (EM) learning | Last observation; stationary prior; known-parameter filter | Adithya Anand |
| M2 Assignment | Which robot takes the oldest task, or wait? | Tabular Q-learning; DQN; Double DQN | Nearest greedy; risk-aware greedy | Soham Bagayatkar |
| M3 Routing | How do all robots move without collisions? | Risk-aware CA*, rolling WHCA*, windowed ECBS | CBS optimum; full-trip ECBS | Minseong Kim |
| System | Does risk information help the whole loop? | Full loop with HMM risk | No risk; current-state oracle | Joint |

The course brief requires that each person works on a different
sophisticated algorithm. This table is the evidence.

---

## Part B. Module 1 (M1): congestion estimation with an HMM (Adithya)

### B1. Why a hidden Markov model

- The quantity we care about (congestion) is hidden.
- It changes over time, and the next state depends on the current state.
- We see it only through noisy, incomplete reports.

This is exactly the setting of a hidden Markov model (HMM): latent states,
Markov transitions, noisy emissions. The HMM separates "how the world
changes" (A) from "how the sensor lies" (B). We use one small discrete HMM
per segment and share the parameters across all segments. One filter update
costs O(|Z|²) = 9 multiply-adds per segment, so the whole map costs about
11,000 to 13,000 operations per tick.

### B2. The forward filter

For one segment s, the belief b_t(z) = P(Z_t = z | reports up to t).

```
Predict:  b̄_{t+1}(z) = Σ_{z'} b_t(z') · A[z'][z]
Update:   b_{t+1}(z) = B[z][y] · b̄_{t+1}(z) / Σ_{z'} B[z'][y] · b̄_{t+1}(z')    (report y arrived)
Missing:  b_{t+1} = b̄_{t+1}                                                  (predict only)
```

Code: `src/mapf_warehouse/probabilistic/filter.py`, class `HMMFilter`.
`update(observation)` calls `predict()` and then, if the observation is not
`None`, multiplies by the emission column and normalises. A new filter
starts at π.

**Worked example (my calculation, true parameters).** Start from the
long-run belief (0.45, 0.36, 0.19). A robot reports "busy". Then no more
reports arrive:

| Moment | Belief (Free, Congested, Blocked) | Risk = 1 − P(Free) |
|---|---|---|
| After the "busy" report | (0.16, 0.75, 0.09) | 0.84 |
| 1 tick later, no report | (0.29, 0.54, 0.17) | 0.71 |
| 2 ticks later | (0.36, 0.44, 0.20) | 0.64 |
| 3 ticks later | (0.39, 0.40, 0.21) | 0.61 |
| 5 ticks later | (0.43, 0.37, 0.20) | 0.57 |
| 10 ticks later | (0.45, 0.36, 0.19) | 0.55 |

The filter lets an old report fade toward the prior. The last-observation
baseline would keep saying 0.84 forever. This difference explains the
calibration result in E1.

**Two time conventions (a subtle point).**
- Online system: the simulator advances the hidden chain and then filters,
  so the first belief used is π·A.
- Offline scoring (E1) and Baum–Welch: time zero uses π directly, then each
  later tick predicts through A and conditions on the report
  (`experiments/m1_metrics.py`, function `predictions()`).

The paper says these conventions must not be mixed when scoring data.

### B3. The risk map

```
ρ_t(v) = b_{s(v),t}(Congested) + b_{s(v),t}(Blocked) = 1 − b_{s(v),t}(Free)
```

Code: `src/mapf_warehouse/integration/risk_map.py`, class `RiskMap`. It
keeps one `HMMFilter` per segment, created lazily at π. `update(position,
report)` updates that cell's segment. `risk(position)` returns
P(Congested) + P(Blocked) for the cell's segment. Every cell of a segment
has the same risk.

Honest caveats:
- Risk is the probability of "not free", not the expected delay. Congested
  (20% delay) and blocked (cannot enter) get the same weight.
- The planner holds the risk map fixed during one planning call. It does
  not forecast risk along the future path.
- `integration/controller.py`, function
  `plan_rolling_window_with_risk_map()`, refuses a risk map that does not
  cover every free cell, so no cell silently falls back to its own filter.
  With risk weight 0, it passes no risk function at all.

### B4. Learning A, B and π with Baum–Welch (EM)

In practice nobody gives you A, B and π. Baum–Welch learns them from report
sequences alone, without hidden labels. It is expectation–maximisation (EM)
for HMMs.

**E-step (scaled forward–backward).** For each sequence n:
- γ_t(i) = P(Z_t = i | all reports of the sequence)
- ξ_t(i, j) = P(Z_t = i, Z_{t+1} = j | all reports of the sequence)

**M-step (normalised expected counts with pseudocount ε).**

```
A[i][j] ∝ ε + Σ_n Σ_{t<T_n} ξ_t(i, j)
B[i][y] ∝ ε + Σ_n Σ_{t: Y_t = y} γ_t(i)
π[i]    ∝ ε + Σ_n γ_1(i)
```

Code: `src/mapf_warehouse/probabilistic/baum_welch.py`.
- `_forward_backward()` (lines 38–109): the forward pass normalises α at
  each tick and stores the scale c_t; the log-likelihood is Σ log c_t. The
  backward pass divides by c_{t+1}. γ is the normalised α·β. ξ is
  normalised per tick. Scaling prevents numerical underflow on long
  sequences.
- A missing report has an emission vector of ones (line 25). It contributes
  no emission count, but its tick still takes part in transition inference.
- `fit_baum_welch()` (lines 112–225): counts start at the pseudocount
  (default 1e-6), add ξ and γ, then normalise each row. π comes from γ at
  time zero. It stops when the change in total log-likelihood is at most the
  tolerance, or at `max_iterations`.
- One iteration costs O(T·|Z|²) per sequence.
- EM does not decrease the likelihood from one iteration to the next (apart
  from the tiny pseudocount effect). It converges to a local maximum, not
  necessarily the global one.

**Study settings** (`experiments/m1_study.py`, function `fit_case()`, and
`configs/experiments/m1_study.json`):
- Training data: 3 training seeds (10000–10002). For each seed, simulate a
  log, apply 10% dropout, keep the first `segments` columns and `length`
  ticks. For the main E1 fits: 8 segments × 200 ticks per seed, so 24
  sequences of 200 ticks, pooled into one fit.
- Five random restarts (seeds 31000–31004). Each restart draws π, every
  row of A and every row of B from a uniform Dirichlet(1, 1, 1).
- At most 300 iterations; tolerance = 1e-6 × the total number of training
  ticks; 120-second time limit per fit.
- Validation: the observation-only log-likelihood on a separate "selection"
  log (seed 9000, its own random stream, 200 ticks, 8 segments, 10%
  dropout). No hidden labels are read.
- Selection (`select_models()`): for each noise level, among fits that have
  a valid state ordering and a finite validation score, keep the highest
  validation log-likelihood. If none qualifies, the model is "unavailable".
- True parameters are used only afterwards, to compute parameter errors.

### B5. Label switching and naming the states

EM does not know which learned state is "Free". Any permutation of the
three states explains the data equally well. We name states by their
emissions (`probabilistic/hmm.py`, function `canonicalize_states()`):
- FREE = the state with the unique highest P(clear | state).
- BLOCKED = the state with the unique highest P(stuck | state).
- CONGESTED = the remaining state.

If there is a tie, or if FREE and BLOCKED would be the same state, the fit
is "not orderable" and cannot be selected. A valid ordering is not proof
that the model is right.

Two error diagnostics (truth used only here): RMSE after the canonical
ordering (`parameter_errors()`), and a permutation-invariant RMSE, the best
of all 6 relabelings (`permutation_error()`).

### B6. The noise dial and the baselines

**Noise** (`probabilistic/robustness.py`, `with_emission_noise()`): blend
each emission row with the uniform distribution:

```
B' = (1 − n) · B + n · (1/3)
```

At n = 0 the sensor is the base B. It still makes errors (a free segment
reports "clear" only 85% of the time). At n = 1 the reports carry no
information about the state.

**The four estimators** (`experiments/m1_metrics.py`, `predictions()`), all
run on identical report logs:

| Estimator | What it does | Parameters it uses |
|---|---|---|
| Known-parameter HMM | The forward filter with the true A, π and the true (noisy) B' | True |
| Learned HMM | The same filter with the validation-selected Baum–Welch model | Learned |
| Last observation | After a report y, belief ∝ π_i · B'[i][y]; hold it until the next report | True π and B' |
| Stationary prior | Always the long-run distribution of A; ignores reports | True A |

The baselines also get the true parameters. So any gain by the filter comes
from how it uses the report history, not from extra knowledge. This makes
the comparison fair, and if anything generous to the baselines.

Why the last-observation and stationary curves coincide from noise 0.5 up
**(my calculation)**: with π = (0.70, 0.20, 0.10) and the noisy B', the
posterior after any single report has its maximum at Free. So
last-observation always predicts Free, exactly like the stationary prior.

### B7. The M1 metrics

Code: `experiments/m1_metrics.py`, `score_predictions()`.

| Metric | Definition | Better |
|---|---|---|
| Accuracy | Fraction of segment-ticks where the most likely state equals the true state | Higher |
| Log loss | Mean of −log(probability given to the true state), clipped at 1e-15 | Lower |
| Brier score | Mean of Σ_z (b(z) − 1[z = true])², range 0 to 2 | Lower |
| ECE | Ten equal-width bins on the top probability; Σ over bins of abs(Σ confidence − Σ correct), divided by N | Lower |

ECE (expected calibration error) asks: when the estimator says "80% sure",
is it right 80% of the time? The code also computes a calibration error for
the risk value itself (`risk_ece`), which the paper does not report.

### B8. What the full system uses

All assignment, routing and system studies (E4 to E9; every config names
`risk_model_path`) use one earlier model learned on dense, noise-free
reports: `results/hmm_segment_learning_m1_c3/learned_model.json`
(3 seeds × 8 segments × 100 ticks, 10% dropout, three restarts). It is close
to the truth:

| | Learned | True |
|---|---|---|
| A, row Free | 0.817, 0.148, 0.035 | 0.80, 0.17, 0.03 |
| A, row Congested | 0.152, 0.701, 0.146 | 0.20, 0.65, 0.15 |
| A, row Blocked | 0.138, 0.279, 0.583 | 0.10, 0.25, 0.65 |
| B, row Blocked | 0.000, 0.075, 0.925 | 0.05, 0.15, 0.80 |

Its long-run distribution is (0.446, 0.382, 0.172), so an unobserved
segment drifts to risk 0.55 **(my calculation)**. The paper does not claim
that the system used a model learned from its own sparse reports.

### B9. E3 patrol sensing

`experiments/m1_data.py`, `patrol_eligibility()`: robots do
non-backtracking random walks (each step picks a random neighbour other than
the previous cell). A segment is eligible at a tick if any of its cells is
within Manhattan distance r of a robot (r = 0, 1 or 2). Robots may overlap in
this fixture. Fleet prefixes and radius masks are nested, so the settings
are directly comparable. The fixture isolates coverage; it does not model
task-driven movement. E9 measures task-driven coverage directly.

### B10. M1 code map

| File | Main contents |
|---|---|
| `src/mapf_warehouse/probabilistic/hmm.py` | `HMMModel` (π, A, B and validation), `canonicalize_states()`, `default_hmm_model()` |
| `src/mapf_warehouse/probabilistic/filter.py` | `HMMFilter`: `predict()`, `update()`, `probabilities()` |
| `src/mapf_warehouse/probabilistic/baum_welch.py` | `_forward_backward()`, `fit_baum_welch()`, `BaumWelchResult` |
| `src/mapf_warehouse/probabilistic/baselines.py` | `stationary_distribution()` (damped power iteration) and older baseline helpers |
| `src/mapf_warehouse/probabilistic/robustness.py` | `with_emission_noise()` |
| `src/mapf_warehouse/probabilistic/io.py` | `load_hmm_model()` from JSON |
| `src/mapf_warehouse/integration/risk_map.py` | `RiskMap`: one filter per segment; `update()`, `risk()`, `snapshot()` |
| `src/mapf_warehouse/integration/controller.py` | `plan_rolling_window_with_risk_map()`: passes risk to the rolling planner |
| `src/mapf_warehouse/simulation/congestion_generator.py` | Hidden chains and noisy reports, three random streams |
| `src/mapf_warehouse/simulation/environment.py` | `step()`: advance, find reporters, update the risk map |
| `src/mapf_warehouse/experiments/m1_data.py` | `simulate_log()`, nested missingness masks, `patrol_eligibility()` |
| `src/mapf_warehouse/experiments/m1_metrics.py` | `predictions()`, `score_predictions()`, `log_likelihood()` |
| `src/mapf_warehouse/experiments/m1_study.py` | Job list, `fit_case()`, `select_models()`, `score_case()`, final-run gate |
| `src/mapf_warehouse/experiments/m1_report.py` | `summarize_m1()`: tables and figures from saved results |
| `configs/experiments/m1_study.json` | Frozen E1–E3 settings |
| `results/paper/m1/drop04-heldout/` | Held-out results (245 jobs) |

The E1–E3 study has 245 jobs: 55 fits (5 noise levels × 5 restarts for E1,
plus 2 log lengths × 3 segment counts × 5 restarts for E2), 100 E1 scoring
jobs (5 seeds × 5 noise × 4 missing levels) and 90 E3 scoring jobs (5 seeds
× 2 maps × 3 fleets × 3 radii).

---

## Part C. Module 2 (M2): task assignment with reinforcement learning (Soham)

Abbreviations for files in this part: ENV =
`src/mapf_warehouse/assignment/environment.py`, TQ = `q_learning.py`,
DQ = `dqn.py`, DD = `double_dqn.py`, BL = `baselines.py` (all in
`assignment/`), TR = `experiments/m2_train.py`, EV = `experiments/m2_eval.py`.

### C1. The decision

- Only the **oldest** unassigned task (the head of the FIFO queue) is
  considered. At most one task is assigned per tick, so a Wait blocks the
  whole queue behind the head task.
- Actions: assign the head task to one of up to c = 3 candidate robots, or
  Wait. Wait is always legal. With an empty queue or no idle robot, Wait is
  the only action (ENV `valid_actions()`).
- Busy robots are never candidates. A robot carries at most one task.

### C2. How the three candidates are chosen

ENV `_candidate_paths()` (lines 613–647):
1. For each **idle** robot, run A* from its cell to the head task's pickup
   on the static 4-neighbour grid. Other robots, congestion and risk are
   ignored here.
2. Drop unreachable robots. Sort the rest by (path length, robot ID).
3. Keep the first three. The result is cached until the task or a robot's
   state changes.

### C3. Reward and return

- After the assignment and **before** movement, the code counts U_t =
  queued tasks + busy robots, then sets r_t = −U_t (ENV lines 362–368 and
  466–468).
- Assignment only moves a task from the queue to a robot, so U does not
  change. **The immediate reward does not depend on the action.** Actions
  affect rewards only later, through movement and completions; the learner
  must find this through bootstrapping.
- A task that arrives at T and completes at T′ is charged T′ − T times, so
  the return is minus the backlog area (total task-time in the system).
- Episodes last 700 ticks (100 warm-up + 600 measured). "Done" is true only
  if the system is empty at tick 700; this happened in 103 of 330 E5
  episodes. Every other episode is a time-limit truncation, which the
  learners store as non-terminal, so the bootstrap term is kept.

### C4. What the learner sees

The observation never contains the true congestion. Learners use only:

**Seven global features** (raw values built in ENV, encoded in DQ lines
25–43; k = 4 and N = log(1 + 10 + k) = ln 15 ≈ 2.708):
1. clip(tick / horizon, 0, 2)
2. log(1 + queue length) / N
3. log(1 + unfinished tasks) / N
4. idle robots / k
5. busy robots / k
6. mean queued-task age / (age + horizon)
7. mean map risk (mean over cells of P(C) + P(B))

**Three features per candidate** (raw in ENV lines 303–310, encoded in DQ
lines 46–58):

```
( d/(d+20),  R/(d+1),  τ/(τ+10) )
d = A* pickup distance;  R = sum of risk over the path, excluding the robot's
own cell and including the pickup;  τ = ticks since the robot became idle
```

The paper writes the shared denominator as max(1, log(11 + k)); the code's
log(1 + 10 + k) is the same number.

### C5. The greedy baselines

BL lines 103–159:
- **Nearest greedy:** minimum (d, robot ID), which is always the first valid
  action.
- **Risk-aware greedy:** minimum (d + α·R, d, robot ID) with α = 5 (in E5
  and in E9).
- Both consider only the three candidates, and neither ever waits when it
  can assign.
- R is summed along the one A* **shortest** path, not a minimum-risk path,
  using the belief from before this tick's sensing update.

Example: robot A has d = 10 and R = 3.0, so its score is 25. Robot B has
d = 14 and R = 1.0, so its score is 19. Nearest picks A; risk-aware picks B.

### C6. Tabular Q-learning

TQ:
- **State key** (lines 177–190): (min(10, queue), min(10, U), idle, busy,
  phase = min(10, ⌊10·tick/H⌋), min(10, ⌊age⌋), min(10, ⌊10·risk⌋)).
- **Action key** (lines 192–222): ("wait") or ("assign", robot ID,
  ⌊d⌋ uncapped, min(20, ⌊4R⌋), min(20, ⌊τ⌋)).
- **Update:** Q ← Q + 0.1·[r + 0.95·max over valid a′ of Q(s′, a′) − Q]; a
  terminal transition has no bootstrap term; missing entries read as 0.
- **Exploration:** ε ← max(0.05, ε·δ) after each update, with
  δ = 0.05^(1/350,000) (TR lines 35–47). ε reaches 0.05 halfway through
  training. Random choices are uniform over valid actions.
- **Greedy choice:** the first strictly best action wins (lines 62–72), and
  actions come in candidate order, so ties go to the nearest robot.

**Why tabular Q behaves like nearest greedy.** All rewards are ≤ 0, so
every visited entry has a negative value, while an unvisited entry reads
as 0. An unvisited action therefore beats every visited one (an implicit
optimistic initialisation), and full ties go to the nearest robot. On the
big maps tabular Q never saw keys with large distances, so it falls back to
nearest greedy: 56 of its 60 big-map episodes are identical to nearest
greedy (checked in `results/paper/m2/e5-v1/episodes.csv`). This is why its
learning curve is flat at the greedy level from the start.

### C7. DQN

DQ:
- **Networks** (`_AdamMLP`, lines 105–217): input → 32 ReLU units → 1
  linear output. He-normal initial weights, zero biases.
- A **candidate network** (10 inputs = 7 global + 3 candidate) scores every
  candidate with the same weights. A separate **Wait network** (7 global
  inputs) scores Wait. Each has an online copy and a target copy.
- **Masking:** only valid actions are scored, sampled or maximised. The
  next state's valid actions are stored in replay.
- **Replay:** 10,000 transitions, uniform sampling without replacement.
- **Updates:** one per environment step once replay holds 32 transitions
  (about 700,000 per run). Target: y = r if done, else
  r + 0.99·max over valid next actions of the target networks. The
  minibatch is split by action type: assignment rows train the candidate
  network and Wait rows train the Wait network, one Adam step each.
- **Loss and optimiser:** mean squared error; Adam with learning rate 0.001,
  β = (0.9, 0.999), ε = 1e-8. Huber loss and gradient clipping exist as
  options but the final runs did not use them.
- **Target network:** hard copy every 100 updates.
- **Exploration:** ε falls linearly from 1 to 0.05 over 350,000 decisions
  (half of training). Every tick counts, including forced Waits.
- **The pilot** (`configs/experiments/m2_pilot.json`, one seed, 300
  episodes) tried a "stable" bundle (lower learning rate, larger batch and
  replay, slower sync, reward scaling, Huber loss, clipping, several γ). The
  original settings won on validation (DQN −2,607.6 against −3,451.0;
  Double DQN −2,705.3 against −2,971.3).

### C8. Double DQN

DD only switches on one flag. The single change (DQ lines 583–590): the
**online** network chooses a* = argmax over valid a′, and the **target**
network evaluates it: y = r + γ·Q_target(s′, a*). This reduces the upward
bias from taking a max over noisy estimates. Two tests check the targets.

### C9. Training

- Nine runs: three learners × training seeds 10000, 10001 and 10002. The
  seed also fixes network initialisation, exploration and replay sampling.
- Episodes alternate between light (0.08) and heavy (0.22) loads.
- Validation every 50 episodes (20 points per run): greedy rollouts on
  validation seeds 9000–9004 at both loads; the score is the mean episode
  reward.
- A strictly better score saves the new best checkpoint, so the earliest
  checkpoint wins ties. The final checkpoint is also kept.
- Baseline validation scores: nearest −2,970.8, risk-aware −2,663.0.
- Selected episodes: tabular 950, 900, 300; DQN 700, 850, 1,000; Double DQN
  900, 700, 350.
- Final mode refuses to run from uncommitted source or config.

### C10. Evaluation and decision replays

- 330 episodes = 6 map-loads (small map at 0.08 and 0.22; Map 1 and Map 2
  at 0.005 and 0.05) × 5 held-out seeds (20000–20004) × 11 policies.
- No exploration and no updates during evaluation (tests check that weights,
  replay and the exploration schedule do not change).
- For each map, load and seed, the three training repeats are averaged
  first; then paired bootstrap and sign tests over the five seeds.
- Decision replays re-run the 90 small-map learned-policy cases and record,
  at each tick where an assignment was possible, whether the policy waited
  and whether it matched nearest greedy's choice. Only about 8% (light) and
  21–24% (heavy) of ticks offered a real choice; the rest were forced Waits.

### C11. Cost per decision

Up to four cached A* searches plus risk lookups along the paths. Then greedy
is O(c); tabular is c + 1 dictionary lookups; DQN is at most three forward
passes of 10 → 32 → 1 plus one of 7 → 32 → 1 (about 1,300 multiply-adds).

### C12. Points an examiner can probe

- **Weak credit assignment:** the reward does not depend on the action at
  that tick, and 76–92% of ticks are forced Waits that still enter replay.
- **Large targets:** with γ = 0.99 and unscaled rewards, targets are about
  −U/(1 − γ), in the hundreds, trained with plain MSE.
- **Feature saturation:** on the 6×6 map d ≤ 10, so d/(d+20) ≤ 1/3. On the
  big maps distances reach hundreds, far outside the training range; the
  slope of d/(d+20) drops from 0.032 at d = 5 to 0.0014 at d = 100.
- **Selection effect:** the best of 20 validation points on 10 validation
  episodes is optimistic.
- **Partial observability:** the features are not shown to be a Markov
  state; the paper claims no convergence guarantee.

### C13. M2 code map

| File | Main contents |
|---|---|
| `src/mapf_warehouse/assignment/environment.py` | `TaskAssignmentEnvironment`: `decision_context()`, `valid_actions()`, `step()`; candidate paths; execution resolution; reward; stall and collision checks |
| `src/mapf_warehouse/assignment/state.py` | Record types for observations, candidates and actions (no feature math) |
| `src/mapf_warehouse/assignment/baselines.py` | Nearest and risk-aware greedy policies |
| `src/mapf_warehouse/assignment/q_learning.py` | `TabularQLearning`: state and action keys, update, exploration |
| `src/mapf_warehouse/assignment/dqn.py` | Feature encoding, `_AdamMLP`, `ReplayBuffer`, `DQNAgent` (targets, masking, updates) |
| `src/mapf_warehouse/assignment/double_dqn.py` | `DoubleDQNAgent`: switches on the Double DQN target |
| `src/mapf_warehouse/experiments/m2_config.py` | Study configuration, seed checks, load schedule |
| `src/mapf_warehouse/experiments/m2_train.py` | Training loop, validation, checkpoint selection, final-run gate |
| `src/mapf_warehouse/experiments/m2_eval.py` | The 330 held-out cases and the decision replays |
| `src/mapf_warehouse/experiments/m2_report.py` | Tables, paired statistics, figures, pilot selection |
| `configs/experiments/m2_study.json`, `m2_e5_evaluation.json` | Frozen settings and the 330 cases |
| `results/paper/m2/train-v1/`, `e5-v1/`, `pilot-v1/` | Checkpoints, curves, held-out results, pilot |

The environment also has a simple mode with independent shortest paths
(no rolling planner). Many unit tests use it; the experiments do not.


---

## Part D. Module 3 (M3): multi-robot routing with heuristic search (Minseong)

Abbreviations: W = `src/mapf_warehouse/algorithms/whca_star.py`, E =
`ecbs.py`, C = `cbs.py`, P = `prioritized_planning.py`, K = `conflicts.py`,
D = `distances.py` (all in `algorithms/`), R =
`src/mapf_warehouse/experiments/m3_routing.py`, S = `experiments/m3_study.py`.

### D1. MAPF basics

Multi-agent path finding (MAPF) finds one path per robot on a shared graph,
over discrete time, with no conflicts.
- A path is a list of cells; index t is the timestep; index 0 is the start.
  Every planner allows "stay" as well as the four moves.
- **Vertex conflict:** two robots on the same cell at the same tick. A robot
  that has finished is treated as staying at its last cell (K lines 36–64).
- **Swap (edge) conflict:** a1[t] = a2[t+1] and a2[t] = a1[t+1]
  (K lines 66–84).
- Allowed: following a robot into the cell it just left, and rotations of
  three or more robots.
- **Sum of costs (SOC):** the sum of the times each robot last enters its
  goal. **Free-flow lower bound (LB):** the sum of each robot's own
  shortest-path distance. SOC/LB ≥ 1.
- Optimal MAPF is NP-hard (Yu and LaValle 2013, cited in the proposal). That
  is why the project uses windowed and bounded-suboptimal planners, and
  optimal CBS only on small instances.

### D2. The heuristic: BFS distance maps

- `distance_map()` (D) runs breadth-first search from the goal over the
  static grid. It gives the exact obstacle-aware distance, ignoring robots
  and risk.
- There is deliberately no cache. CA* runs one BFS per robot per call;
  WHCA* runs one per robot per priority-order attempt; CBS and ECBS run one
  per goal per call.
- The heuristic is admissible and consistent: each non-goal step costs at
  least 1 and changes the distance by at most 1; a free goal wait keeps the
  distance at 0.
- Manhattan distance is used only by the single-robot `astar.py` and
  `risk_aware_astar.py`, not by the M3 experiment planners. (The M2
  candidate search uses `astar.py`.)

### D3. The low-level searches at a glance

| Search | Step cost and f | Duplicates | Limit |
|---|---|---|---|
| CA* (P lines 42–138) | unit cost; f = t + d | state marked visited when generated | horizon rows·cols + reserved lengths + 1 |
| WHCA* (W lines 256–345) | g += 1 + β·ρ(v) + η_W·[wait]; f = g + d | best-cost labels; skip stale entries | no expansion at t ≥ w |
| CBS (C lines 84–194) | unit cost; f = t + d | visited when generated | rows·cols + latest constraint time + 1 |
| Windowed ECBS (E lines 96–139) | the paper's c_i (0 for a goal wait) | labels; skip stale entries | returns at the first popped state with t = w |
| Full-trip ECBS with risk (E lines 396–463) | 1 + β·ρ, no wait penalty | labels | as CBS |

On equal f, every search expands the state with smaller g first, then the
smaller (row, column).

### D4. CA* (Cooperative A*, prioritized planning)

- Robots plan one at a time in a fixed order (R01, R02, ...). Each robot
  plans a full trip in space-time against the **reservations** of the
  earlier robots' paths (vertices and swaps). Earlier robots stay reserved
  at their goals forever.
- Goal acceptance: a robot may finish only after the last time any earlier
  path visits its goal.
- In E6, CA* replans full trips every tick and commits one step. It uses no
  risk and no wait penalty.
- It returns no plan if two robots share a start or goal, if a goal is
  unreachable, if an earlier path starts on this robot's start or ends on
  its goal, or if a search empties.
- **Incomplete:** no backtracking over orders, and earlier robots ignore
  later robots' cells, so it can fail when a solution exists (up to 7 of 100
  failures at k = 6 in E8).

### D5. Rolling WHCA* (Windowed Hierarchical Cooperative A*)

The experiments use `plan_whca_window(planner="whca_star")` (W lines
26–136), from E6–E8 through R and from E9 through the assignment
environment.

1. **Priority rotation.** The caller passes a starting priority (the tick
   number), so the first robot rotates every tick.
2. **Orders tried.** Only the k cyclic rotations of the robot order, not all
   k! orders (W lines 110–136). The first robot in an order sees an empty
   reservation table; each later robot plans against the paths already
   planned.
3. **One robot's window search** (`_windowed_a_star`): space-time A* up to
   w = 8 steps, with step cost 1 + β·ρ(v) + η_W for a wait.
4. **Goal acceptance.** A goal state is accepted only if no reserved path is
   on the goal at any time from now to the end of the window (W lines
   286–291). So WHCA* returns a goal-holding path whenever one exists.
5. **Boundary choice.** If no goal path is accepted, it picks the state at
   t = w with the smallest (g + d, d, (row, column)).
6. **Joint check.** If any robot finds no path, or the joint window has a
   conflict, try the next rotation. If all rotations fail, return no plan.
7. **Commit.** Keep the first h + 1 positions (h = 1 in E6, E8 and E9).
   With h = 1 the robots replan every tick with the newest risk.
8. **Early replanning.** A cached plan is reused only if every robot is on
   its planned cell; any execution deviation or goal change forces a
   replan.
9. **Yield waypoints** (in the assignment environment): duplicate targets
   are not allowed, so a robot whose target is already claimed gets a
   "yield" goal (its own cell if free, else the nearest free cell).

The "hierarchical" part of Silver's WHCA* (reverse-resumable A* for the
abstract distance) is replaced here by an exact BFS distance map,
recomputed in every call.

### D6. CBS (Conflict-Based Search, the optimal reference)

C lines 197–400:
- **Node:** a set of constraints, one path per robot, the cost Σ(len − 1),
  and the conflict list.
- **Conflict chosen:** the earliest timestep, vertex conflicts before swaps.
- **Branching:** one child per robot in the conflict. A vertex conflict
  adds the constraint (robot, t, cell); a swap adds an edge constraint on
  that robot's own move. Constraint sets already seen are skipped; children
  with no path are dropped.
- **Low level:** replan only the constrained robot with A*. A goal arrival
  counts only if no later constraint forces the robot off its goal.
- **OPEN:** ordered by cost, ties first in, first out.
- **Optimality:** SOC-optimal whenever it returns (unit costs, exact low
  level, distinct goals); a test compares it with an exhaustive joint
  search. No symmetry reasoning.
- **Limits in E8:** 5,000 high-level nodes and 20 seconds. It returned no
  solution on 15 of 500 instances because of the node cap; full-trip ECBS
  solved those 15, so they are feasible.

### D7. ECBS (bounded-suboptimal CBS)

- `planner="ecbs"` is the **windowed** variant (`ecbs_window`, which calls
  `ecbs(window_size=w)`). `"ecbs_full_trip"` solves to the goals, then cuts
  or pads the paths to w + 1 positions.
- **Focal selection** (E lines 277–297): let L be the lowest cost in OPEN;
  take every node with cost ≤ ω·L; expand the one with the fewest
  conflicts (then lower cost, then insertion order); put the rest back.
- **Low level is exact A*.** The published ECBS (Barer et al. 2014) also
  uses focal search at the low level; this variant does not.
- **Node cost (windowed):** J_w for all robots:
  Σ_i [Σ_{t=1..w} c_i + d(x_w, g_i)] (E lines 84–93), with c_i = 0 for a
  goal wait, else 1 + β·ρ(v) + η_W·[wait].
- **What ω bounds:** the returned window's J_w is at most ω times the
  optimum for that same window. It says nothing about executed SOC, service
  time or completion. For full trips with unit costs it bounds SOC; E8 found
  no violation.
- **Failure:** returns no window at the node cap (25 in the system and in
  E6–E8 rolling runs), an empty OPEN, or a root failure. The caller records
  "no window".
- **A useful consequence (derived from the code):** waiting in place for the
  whole window is always conflict-free, and the window's search space is
  finite. So without a cap, windowed ECBS always returns a window, and every
  windowed-ECBS failure in E6–E8 came from the 25-node cap.

### D8. The risk-aware step cost

- WHCA*: W lines 316–320. Windowed ECBS: E lines 69–81. Full-trip ECBS: E
  lines 450–453 (no wait penalty allowed there).
- Risk is a **fixed snapshot per call**: callers pass a function that
  ignores time. The planning API accepts ρ(v, t), and tests use that, but
  the experiments never pass time-varying risk.
- Risk comes from the M1 `RiskMap.risk` (P(C) + P(B)), from the oracle
  (1 or 0), or is 0 (no-risk condition).
- The terminal distance d has no risk term. This is the root of
  Proposition 1's failure mode.

### D9. Execution and failure semantics

- If the planner returns nothing, every robot holds for that tick and the
  failure is counted. The rolling path never switches to another planner.
- Movement resolution (R lines 135–190; the same logic in the assignment
  environment): blocked target → stay (blocked count); congested target →
  stay with probability q = 0.2 (delay count); swaps → both stay; two robots
  aiming at one cell → the lower robot ID enters; moves into a staying
  robot are rejected, repeated until nothing changes; any remaining
  collision raises an error.

### D10. E6 episodes and how the metrics are computed

- Instance: the first k connected rows of scenario file i (unique starts and
  goals), paired with seed i. Each robot goes from start to goal once.
- 20 warm-up ticks, then each tick: advance congestion and the M1 filter,
  plan if needed, resolve the moves.
- A planning call over 5 seconds ends the episode ("planning_timeout"); an
  episode over 300 seconds ends as "episode_timeout"; the 1,000-tick cap
  gives "step_cap". "Complete" means all robots stand on their goals at the
  same tick.
- SOC = sum of last-arrival ticks (completed episodes only). LB = sum of BFS
  distances. ms/call = each episode's mean call time, averaged over
  completed episodes. Blocked and delays = summed counts, averaged over
  completed episodes. "Done" = completed episodes out of 20.

### D11. E7 static replication: how a cycle is "proven"

- Setup: 2 robots, scenario files 1–5 on both maps, the fixed historical
  risk snapshot, w = 8, h = 4, ω = 1.2, priority fixed, β in {0, 1, 2, 5},
  η_W in {0, 1.3} (full-trip ECBS only η_W = 0), 2,000-step cap.
- The measured risk range of the snapshot is 0.9576 on both maps.
- **Proven cycle:** the replay is deterministic (no congestion, fixed risk,
  fixed tie-breaks, node caps counted in nodes, not seconds). Before each
  call it stores the full controller state (positions and priority). If a
  state repeats, the controller must repeat forever. This proves a cycle of
  the controller, not that the instance is unsolvable.
- **Replay-alone test:** each stuck robot is replayed alone, with and
  without risk. All 126 stuck robots (in 76 cycles) cycle with risk and
  finish without it.
- **Wait penalty:** with η_W = 0, 32 of 38 cycles were all-wait; with
  η_W = 1.3, all 38 involved movement. When waiting is expensive, the plan
  starts with a move, so the robot shuttles between cheap cells instead of
  standing still.

### D12. E8 instances

- Crops: random 12 × 24 windows; keep the largest connected component (at
  least 24 cells); sample 6 distinct starts and 6 distinct goals; fleets
  k = 2 to 6 use the first k pairs. 10 seeds × 5 crops × 2 maps × 5 fleets
  = 500 instances.
- Ratio = planner SOC / CBS SOC where both completed. "Int." = CBS-solved
  instances whose optimum exceeds the LB.
- A detail the paper does not spell out: windowed ECBS's E8 failures are
  single node-cap failures after which the held state repeats (its priority
  does not rotate), not back-and-forth oscillations. WHCA*'s 40 E8 cycles
  do involve movement or all-wait patterns.
- The head-on corridor cycle: with k = 2 and h = 1, the first robot
  advances and the second retreats; next tick the priority flips, so the
  positions and priority repeat. CBS plans both robots globally and solves
  these.

### D13. Proposition 1 and the code

The proof needs an exact optimal window from the current cell (the
windowed ECBS low level; with one robot the root has no conflicts), a free
goal wait (so V(goal) = 0), and re-solving after h ≤ w steps. The WHCA*
clause relies on WHCA* preferring a goal-reaching window when one exists.
Tests: 80 random grids per planner; the tick bound is asserted for ECBS,
completion for WHCA*.

### D14. Code that exists but is not in the paper

- `plan_rolling_window_with_risk_map()` in `integration/controller.py`: a
  thin wrapper used only by an integration test (its default risk weight is
  5.0).
- The legacy `whca_star()` in W (falls back to CBS) and
  `pure_whca_star.py` (an older standalone variant): used only by demos and
  tests.
- `pbs.py` (priority-based search): used only by `animation.py` and its
  tests.

### D15. Paper-versus-code notes

1. The paper explains WHCA*'s slowness by its per-robot distance maps. That
   is true but incomplete: WHCA* also re-runs BFS for each order attempt,
   scans all reserved paths for every successor, and searches the whole
   window when the goal is beyond w, while the ECBS low level stops at the
   first state with t = w. There is no profiling, so the split is unknown.
2. The paper lists vertex contention before swaps in execution; the code
   resolves swaps first. The outcome rules are the same.
3. WHCA*'s window cost is not exactly J_w: it charges the wait penalty even
   for waits at the goal, and it prefers any goal-holding path over a
   cheaper boundary window. The paper defines J_w for ECBS and mentions the
   goal preference in the proof.
4. The E8 table caption omits the 20-second limits and the 5,000-node cap
   on full-trip ECBS.
5. The 25-node cap is configured for E9, but E9's primary planner is WHCA*;
   the cap matters only for ECBS runs.

### D16. M3 code map

| File | Main contents |
|---|---|
| `src/mapf_warehouse/algorithms/conflicts.py` | `detect_conflicts()`: vertex and swap conflicts |
| `src/mapf_warehouse/algorithms/distances.py` | `distance_map()`: BFS distances (no cache) |
| `src/mapf_warehouse/algorithms/astar.py`, `risk_aware_astar.py` | Single-robot A* (Manhattan heuristic); used for M2 candidate paths and demos |
| `src/mapf_warehouse/algorithms/prioritized_planning.py` | CA*: `_time_aware_astar()` and reservations |
| `src/mapf_warehouse/algorithms/whca_star.py` | `plan_whca_window()` (rolling WHCA*, windowed and full-trip ECBS dispatch), `_windowed_a_star()`, `RollingHorizonPlan`, legacy `whca_star()` |
| `src/mapf_warehouse/algorithms/cbs.py` | CBS: nodes, constraints, `_constrained_astar()` |
| `src/mapf_warehouse/algorithms/ecbs.py` | ECBS: focal selection, `_window_step_cost()`, windowed and full-trip searches |
| `src/mapf_warehouse/algorithms/pbs.py`, `pure_whca_star.py` | Not used in the paper |
| `src/mapf_warehouse/experiments/m3_routing.py` | Episodes, `resolve_moves()`, metrics, deterministic `rolling_replay()`, E8 crops |
| `src/mapf_warehouse/experiments/m3_study.py`, `m3_config.py`, `m3_report.py` | E6–E8 job lists, settings, tables and figures |
| `configs/experiments/m3_study.json` | Frozen E6–E8 settings |
| `results/paper/m3/heldout-v1/` | Held-out results (550 jobs: 543 complete, 7 capped) |


---

## Part E. Shared simulator, experiment harness and statistics

Abbreviations: run = `src/mapf_warehouse/experiments/runner.py`, sto =
`experiments/storage.py`, stat = `experiments/statistics.py`, ss =
`experiments/system_study.py`, sr = `experiments/system_report.py`, tg =
`simulation/task_generator.py`, prog = `simulation/progress.py`, aenv =
`assignment/environment.py`, cn = `paper/check_numbers.py`.

### E1. One study, end to end

Command form: `uv run python -m mapf_warehouse.experiments <study> --purpose
final --config <file> --output <dir>` (the CLI is
`experiments/__main__.py`). A batch run (sto `run_batch`):
1. Check the purpose (smoke, pilot or final) and that the case configs are
   unique.
2. Record provenance: the git commit, dirty flags, SHA-256 hashes of the
   source, tests, configs, `pyproject.toml`, `uv.lock` and every input
   file, and the Python and package versions.
3. Apply the **final-run gate** (final purpose only), then create a new
   output directory and take a file lock.
4. Write a manifest: one entry per case, with an ID (the first 16 hex
   digits of the config's SHA-256), its random streams and status
   "pending".
5. Run each case in `cases/<id>/attempt-NNN/` under the remaining time
   budget. Write `result.json`, `tasks.csv` and `ticks.csv`; rewrite the
   manifest atomically after each case.
6. Write `episodes.csv` (one row per case) and the total runner time.

The report step reads only the manifest and `episodes.csv`, writes the
summary, paired and matching tables, and stops if any trace hash disagrees
(sr lines 142–166).

**Resume.** Allowed only if the config hash, purpose, source and input
hashes, and Python and package versions all match. Interrupted cases run
again; failed cases stay failed; the budget counts every attempt.

**Timeouts.** POSIX alarm signals (`simulation/deadlines.py`); nested limits
use the earliest deadline. In E9: 5 seconds per planner call, 120 seconds
per episode, and the remaining batch budget. A planner timeout ends the
episode as "planning_timeout". A planning failure is different: the plan
is empty and the robots wait.

### E2. The final-run gate (verified in sto lines 83–105)

A final run is refused unless:
1. The source is clean: any changed path outside `results/` and `tmp/`
   counts as dirty, including untracked paper drafts.
2. Every input file (map, scenario, segment CSV, risk model, checkpoint) is
   inside the repository and tracked by git.
3. Every seed is a reserved evaluation seed (20000–20009).
4. The list of case configs equals a committed JSON file in
   `configs/experiments/`.

The gate runs before the output directory exists. Pilots skip it. The code
does not technically stop a second final run into a new directory; "run
held-out seeds once" is a project rule, recorded in the acceptance records.

### E3. Seeds and trace hashes

- `derive_seed(master, stream)` (`simulation/random_seeds.py`): the first
  8 bytes of SHA-256 of `"master:stream"`, read as a big-endian integer.
- Named streams: `tasks`, `congestion` (which splits into `state`,
  `emission` and `dropout`), `movement`, and a separate `policy` seed
  (19000; evaluation draws nothing from it).
- **Per-tick hashes:** one SHA-256 over the hidden state of every segment,
  one over the tasks that arrived that tick. **Per-episode hashes:** a
  SHA-256 over all 700 per-tick digests.
- **The audit:** all completed cases for one map, load and seed must share
  both digests. All 40 primary and 4 secondary E9 groups pass.
- **What this proves:** identical task streams and identical hidden
  congestion across conditions. **What it does not prove:** identical
  reports or delays, because those draws happen only near robots, and the
  robots move differently.

### E4. Task generation and the measurement window

- Each tick 1–700: N_t ~ Poisson(λ) new tasks (tg). The generator picks a
  connected component with weight |C|(|C| − 1), then two distinct cells
  uniformly, and checks with A* that a route exists. Each proposal map is
  one connected component, so endpoints are uniform over ordered pairs of
  distinct free cells.
- Warm-up ticks 1–100; measured ticks 101–700; maximum 700 steps, so a step
  cap cannot happen in E9.
- No drain: every episode is exactly 700 ticks. This gives every condition
  the same exposure and traces of equal length for the hashes.
- Unfinished tasks = queued + busy robots. "Complete" means no unfinished
  task at tick 700; "horizon_reached" is the expected censoring.

### E5. Metric definitions in code (run lines 120–178)

| Metric | Exact definition |
|---|---|
| Throughput | Completions in ticks 101–700 ÷ 600 (includes tasks that arrived in warm-up); × 100 for "per 100 ticks" |
| Backlog area | Sum over measured ticks of unfinished tasks, counted after assignment and before movement |
| Service time | Mean (and 95th percentile) of completion tick − arrival tick, completed tasks only |
| Blocked attempts | Moves into a blocked cell (the robot stays); counted before conflict resolution |
| Delays | Moves into a congested cell that fail with probability 0.2 |
| Planning ms per tick | Time inside the rolling planner only (not the candidate A* or the yield search) |
| Sensing coverage | Eligible segment-ticks ÷ all segment-ticks (eligible = a robot within Manhattan distance 1) |
| Report rate when eligible | A separate metric (about 90%, because of the 10% dropout) |
| Execution conflicts | Moves reverted by the resolver (swaps, shared targets, moves into a waiting robot) |
| Committed collisions | Checked after resolution; any collision raises an error, so zero holds by design |
| Stall | prog: a busy robot with 20 ticks without a new best BFS distance to its target; a group stall needs at least 2 such robots |

### E6. The statistics code (verified in stat lines 9–52)

```
difference = treatment − reference, per seed (or instance)
sign test:  ties excluded; p = min(1, 2 · Σ_{k ≤ min(pos, neg)} C(n′, k) / 2^{n′}), n′ = non-ties
bootstrap:  numpy default_rng(5100); 10,000 resamples of the units with replacement;
            interval = 2.5% and 97.5% quantiles of the resampled means; none if n < 2
```

- Example with ties: 2 lower, 4 higher, 4 tied → n′ = 6 → p = 0.69.
- The fixed bootstrap seed makes every interval reproducible.
- With two seeds (the focused E9 cases), the bootstrap interval is simply
  the range of the two differences, which is why those cases are only
  descriptive.
- E9 pairs use the seeds that both variants have; missing seeds are listed.
  DQN's three checkpoints are averaged within each seed before pairing.

### E7. E9 conditions in code (run lines 70–80)

| Condition | Risk for assignment | Risk for routing |
|---|---|---|
| no_risk | 0 | 0 |
| hmm_risk | HMM | HMM |
| oracle_system | oracle | oracle |
| oracle_planner | HMM | oracle |
| hmm_assignment | HMM | 0 |
| hmm_planner | 0 | HMM |

- HMM risk = P(C) + P(B) from the learned model; oracle risk = 1 if the
  hidden state is not free, else 0 (at tick 0 only, the prior).
- The oracle sees the state of the current tick, which is the same state
  execution applies. It never sees the future.
- **The 36 focused cases:** seeds 20005 and 20006 × 2 maps × λ = 0.05 × 9
  variants: the reference (HMM), windowed ECBS, nearest greedy,
  hmm_assignment, hmm_planner, oracle_planner, and three DQN checkpoints.
- E9 robots start at the first four unique free start cells of
  `-random-1.scen`; the scenario goals are not used (tasks set the goals).

### E8. Maps and segments in code

- `benchmarks/movingai.py`: `.` `G` `S` are passable; `@` `O` `T` `W` are
  obstacles; an unknown symbol or a wrong size raises an error. Scenario
  coordinates are converted from (x, y) to (row, column).
- `benchmarks/aisle_segments.py`: each cell takes the direction of its
  longer straight run (ties horizontal); adjacent cells in that direction
  form one segment. The validator checks that every free cell appears
  exactly once and that every segment is one connected straight run. The
  runner loads the archived CSV mappings and validates them.

### E9. Reproducibility tooling

- `paper/check_numbers.py`: reads `main.tex`, rebuilds each results table
  from its CSV, recomputes every quoted number (half-up rounding) and
  requires that exact text in the paper, and fails on any number that no
  check covers. A few constants ("Apple M5", "12 summed runner-hours") are
  only whitelisted, not checked against data.
- `paper/figures.py`: redraws the four figures from frozen CSVs and removes
  the date from the PDFs.
- `paper/build.py`: checks the hashes of the AAAI kit files, fixes the build
  date, fails on LaTeX warnings, and records the SHA-256 of the inputs and
  of the PDF.
- `scripts/fresh_clone_check.sh`: clone → `uv sync --frozen` → pytest →
  ruff → 8 smoke runs → 5 report rebuilds → figures → check that nothing
  changed except PDF dates → number check → optional paper build. It does
  not rerun the held-out experiments.

### E10. Budget and runtimes

- Planned budget: 12 runner-hours in total, of which 2.5 hours for E9.
- E9 final runs: commit `ed5b3bf`, clean source, one attempt per case;
  primary 2,478.7 s (13.6–29.0 s per case), secondary 707.2 s; 64.6 minutes
  including pilots.
- No errors, timeouts, unrun cases or step caps in E9. Execution conflicts:
  21 (primary) and 1 (secondary); stall events: 2 and 0.

### E11. Small facts behind the E9 wording

- "37 served every task" includes 6 lower-load episodes that had no tasks at
  all in the window (seed 20006).
- "0.62–0.83% in every condition" is the range of condition means; single
  episodes range from 0.51% to 0.93%.
- Seeds are independent within one map and load. The same seeds run in all
  four map-load groups, and the congestion trace is the same at both loads.
- A wait costs at least 1 + 1.3 = 2.3, while a step into a cell with risk 1
  costs only 1.3. Over one 8-step window, risk adds at most 8 × 0.3 = 2.4.
  So at β = 0.3, risk mostly chooses between paths of almost equal length;
  it rarely makes a robot wait.


---

## Part F. The criteria: how success is judged

### F1. The course criteria

From the course brief (`Project_description`, CS 5100, Prof. Chris Amato):

| Requirement in the brief | Where the project meets it |
|---|---|
| Learn more advanced AI methods than in class and test them | HMM filtering and EM; DQN and Double DQN; CA*, WHCA*, CBS, ECBS |
| Implement a method on your own, not just call an LLM | All algorithms are in `src/mapf_warehouse/`; the DQN is plain NumPy (no PyTorch) |
| Each group member works on a different sophisticated algorithm | M1 (Adithya), M2 (Soham), M3 (Minseong); see Part A5 |
| Show that you understand the method | Equations, algorithms, Proposition 1 with a proof sketch, failure analysis |
| Analyze results: when does it succeed, when does it fail? | Every study keeps failures; the Discussion is titled "Where the Methods Succeed and Fail" |
| AAAI format, code link, sections Abstract to Conclusion | 12-page AAAI-27 draft with the GitHub link in a footnote |
| Due 15 December 2026 at midnight, no extensions | Experiments frozen; release steps remain |

### F2. The hypotheses are the scientific pass/fail criteria

The proposal stated four hypotheses "to test, not assume":

- **H1 (M1).** Filtering beats the last observation and the stationary
  prior, and the gain grows as reports become sparser and noisier.
- **H2 (M2).** DQN beats nearest-robot greedy assignment under heavy load;
  beating risk-aware greedy is the key test.
- **H3 (M3).** CA* is fastest but fails most as the fleet grows; windowed
  ECBS gives the fewest delays at the highest planning cost.
- **H4 (System).** The risk map raises throughput over no estimation, and
  the gap to the oracle measures the cost of uncertainty.

### F3. Metrics, module by module

**M1** (definitions in Part B7): accuracy, log loss, Brier score, ECE.

**M2 and the system:**

| Metric | Definition | Better |
|---|---|---|
| Throughput | Completed tasks per tick in the 600-tick measurement window (E9 reports per 100 ticks) | Higher |
| Backlog area | Sum over measured ticks of unfinished tasks; unit "task-ticks"; equals minus the return | Lower |
| Service time | Mean ticks from arrival to delivery, over **completed tasks only** | Lower, but read with backlog |
| Wait rate | Share of decisions where the policy waited although an assignment was possible | Context |
| Validation reward | Mean return on validation seeds; used to pick checkpoints | Higher |

**M3:**

| Metric | Definition | Better |
|---|---|---|
| SOC | Sum of costs: total executed steps (moves and waits) of all robots until they reach their goals | Lower |
| LB | Free-flow lower bound: the sum of each robot's own shortest-path length, as if alone | n/a |
| SOC/LB | Executed cost relative to the bound; always at least 1 | Lower |
| ms/call | Planning time per planner call | Lower |
| Done | Episodes finished before the step cap (1,000 ticks in E6) | Higher |
| Blocked | Attempted entries into blocked cells | Lower |
| Delays | Congestion delays (entries into congested cells that were delayed) | Lower |
| Cost ratio (E8) | Planner SOC divided by the CBS optimum, where both finished | Closer to 1 |

**System-only diagnostics:** planning ms per tick; sensing coverage (share
of segment-ticks with an eligible reporter); prevented execution conflicts;
committed collisions (must be zero); the stall indicator (at least two busy
robots each go 20 ticks without getting closer to their targets; a
diagnostic, not a deadlock proof).

### F4. Protocol criteria: what makes a result count

1. **Validation picks, held-out tests.** Seeds are split three ways:
   training (10000–10002), validation (9000–9004) and held-out evaluation
   (20000–20009). Validation seeds chose every model, checkpoint and
   setting.
2. **One run, committed code.** Held-out seeds ran once, from committed
   source and config files. The runner refuses a final run from uncommitted
   code or unreserved seeds. No held-out outcome changed a setting. This is
   close to preregistration.
3. **Keep every failure.** Step caps, planning failures, unfinished tasks
   and nonconverged fits stay in the results.
4. **Pair the comparisons.** The same seed runs under each condition, so
   seed-to-seed variation cancels. The unit is the seed (E1, E5, E9) or the
   instance (E6 to E8), never a robot-tick or a segment-tick, because those
   are correlated.
5. **Report intervals and an exact test.** Mean paired difference, 95%
   percentile bootstrap interval (10,000 resamples), exact two-sided sign
   test. The tests are exploratory: they are not adjusted for multiple
   comparisons.
6. **Read cost with completion and latency with backlog.** See F5.

### F5. Three metric traps (good material for PhD questions)

1. **Calibration alone is not enough.** The stationary prior has the lowest
   ECE in E1 (0.014) because it is honestly uncertain, but it is nearly
   useless (46% accuracy). Log loss and the Brier score reward an estimator
   that is both sharp and calibrated.
2. **Service time can reward finishing less.** It averages only completed
   tasks. A policy that leaves hard tasks unfinished can show a lower mean.
   Always read it next to backlog.
3. **Path cost counts only finished runs.** A planner that stalls on hard
   instances can look cheap. Always read cost next to completion.

### F6. How to read the statistics

**The p-value floor.** In an exact two-sided sign test, if all n units
agree, p = 2 × (1/2)^n. More generally, p = 2 × P(X ≥ observed) for
X ~ Binomial(n, 1/2).

| Units | All agree | Example from the paper |
|---|---|---|
| 5 seeds (E1, E5) | p = 0.0625 | "positive for all five seeds (p = 0.0625)" |
| 10 seeds (E9) | p = 0.002 | "fewer on all ten seeds (p = 0.002)"; 9 of 10 gives p = 0.02; 8 of 10 gives p = 0.11 |
| 20 instances (E6) | p ≈ 0.000002 | 18 of 20 gives p = 0.0004; 17 of 20 gives p = 0.0026 |

So "p = 0.0625" means all five seeds agree. It is the strongest result that
five seeds can give, and it is still above 0.05. The paper says this
openly.

**Words.** "Detectable" means the 95% interval excludes zero. "Not
detectable" means this sample cannot distinguish the difference from zero.
It does not prove that there is no effect.

**Why a sign test?** It is exact and makes no assumption about the shape of
the differences, which suits 5 to 20 units. It ignores magnitudes, so the
bootstrap interval reports the size. With 5 to 10 units the bootstrap
distribution is coarse, so the paper calls the intervals descriptive.

---

## Part G. Results, study by study

### Numbers to know

| Topic | Number |
|---|---|
| Maps | 161 × 63 with 1,201 segments; 170 × 84 with 1,402 segments |
| Sensing in the full system | Robots observed only 0.62–0.83% of segment-ticks |
| E1 accuracy (no noise, 75% missing) | Known filter 58.4%, learned 58.2%, last observation 55.3%, prior 46.2% |
| E1 calibration | ECE 0.029 (filter) against 0.199 (last observation) |
| E1 failure | Learned filter 22.2% against prior 46.2% (uninformative reports, 75% missing) |
| E2 | Transition RMSE 0.019 (noise 0) against 0.260 (noise 0.5); 36 of 55 fits converged |
| E3 | Segments reportable in only 0.28–6.4% of segment-ticks |
| E4 | Waiting 91.5% at episode 50; 0.43% (DQN) and 0% (Double DQN) at episode 1,000 |
| E5 | DQN backlog +466, +746, +491 task-ticks against risk-aware greedy; 5 of 5 seeds each |
| E6 | Planner costs within 1.6%; 8 robots: windowed ECBS 17.4 ms, WHCA* 38.1, CA* 60.7 per call |
| E6 risk | β = 0.3: cost −8.2% and −6.3%; blocked entries −30% and −24% |
| E7 | ρ_max − ρ_min ≈ 0.96; 80 of 80 runs finished inside the condition; 76 of 80 cycled outside |
| E8 | Finished plans at most 6.8% above optimal on average; full-trip ECBS solved 500 of 500 |
| E9 | Blocked −14% and −28%; delays −7% and −11%; throughput no detectable change |
| E9 capacity | 30.1 arrivals per window, 9.2–10.2 completed; 188 saved robot-ticks = 7.8% |
| E9 oracle | HMM got 83–93% of the oracle's cut in blocked entries, 38–53% of its cut in delays |
| Statistics | 5 seeds: smallest p = 0.0625; 10 seeds: 0.002 |
| Engineering | 413 tests; one laptop; budget 12 runner-hours |

### The nine studies

| Study | Module | Question | Held-out size |
|---|---|---|---|
| E1 | M1 | Which estimator is best under noise and missing reports? | 5 seeds × 5 noise × 4 missing levels |
| E2 | M1 | Does Baum–Welch recover the true parameters? | 55 fits (11 settings × 5 restarts) |
| E3 | M1 | How much do robots observe on the real maps? | 5 seeds × 2 maps × 9 sensing settings |
| E4 | M2 | How do the learners train? | 3 learners × 3 training seeds × 1,000 episodes |
| E5 | M2 | Learned against greedy assignment | 5 task seeds × 3 maps × 2 loads × 11 policies = 330 |
| E6 | M3 | Planner scaling under live congestion | 10 instances × 2 maps × 2 fleet sizes × 7 rows = 280 |
| E7 | M3 | Parameter sensitivity; the high-β failure | 160 live episodes; 10 static instances |
| E8 | M3 | How close to optimal? | 500 instances, k = 2 to 6 |
| E9 | All | Value of risk information in the full system | 10 seeds × 2 maps × 2 loads × 3 conditions = 120, plus 36 |

Defaults unless a study varies them: k = 4 robots in E4, E5 and E9; dropout
m = 0.1; delay q = 0.2; routing w = 8, h = 1, ω = 1.5, β = 0.3, η_W = 1.3;
100 warm-up and 600 measured ticks. Loads: 0.08 and 0.22 tasks/tick on the
small map, 0.005 and 0.05 on the big maps. Metered runner time including
pilots: M1 21.9 min, M2 172.5 min, M3 93.7 min, E9 64.6 min.

### E1. Which estimator is best? (M1)

**Setup.** 8 synthetic segments, 200 ticks, 5 held-out seeds. Noise n in
{0, 0.25, 0.5, 0.75, 1}; missing probability in {0, 0.25, 0.5, 0.75}. The
four estimators score identical logs. Hidden labels are used only for
scoring.

**Result (noise 0, 75% missing):**

| Estimator | Accuracy | Log loss | Brier | ECE |
|---|---|---|---|---|
| Known-parameter HMM | 58.41% | 0.877 | 0.524 | 0.029 |
| Learned HMM | 58.19% | 0.886 | 0.528 | 0.033 |
| Last observation | 55.33% | 1.161 | 0.643 | 0.199 |
| Stationary prior | 46.21% | 1.042 | 0.631 | 0.014 |

- Both filters are the most accurate. Their larger advantage is
  calibration: the filter lets an old report decay toward the prior.
- Learned minus prior: +12.0 accuracy points, 95% CI [11.2, 13.2],
  positive for all five seeds (p = 0.0625).
- Last observation has a worse log loss than the prior (1.161 against
  1.042) despite higher accuracy. Confidently stale beliefs are punished
  harder than honest uncertainty.
- With every report present (0% missing, noise 0): learned filter 78.25%
  against last observation 78.33% in accuracy, but a lower log loss (0.549
  against 0.678). **(My calculation:** with this B, the best possible
  accuracy from a single report is about 78.7%, so both are near the
  ceiling.)
- The known-parameter filter never falls below the prior. The learned
  filter does: from noise 0.5 upward it is below the prior, and with
  uninformative reports and 75% missing it reaches 22.2% against 46.2%.

**H1 is not supported.** The gain is not monotone: at zero noise the gap
over last observation widens with missingness, but at noise 0.25 it
narrows.

**Why.** The filter is sound. The weak link is learning the parameters from
unlabeled, noisy reports. With correct parameters, the filter's posterior
is the Bayes-optimal predictor under the model, so in expectation it cannot
do worse than ignoring the reports. With wrong learned parameters, nothing
protects it. At noise 1 the reports carry no state information, so EM has
nothing that anchors which learned state is "Free".

### E2. Does Baum–Welch recover the parameters? (M1)

- Within 300 iterations, 36 of 55 fits converged and 54 allowed the
  emission-based state ordering.
- The selected zero-noise model: RMSE 0.019 (transition), 0.023 (emission),
  0.087 (initial).
- The selected noise-0.5 model converged after 106 iterations, but its
  RMSE is 0.260, 0.163 and 0.328. Even the best relabeling leaves a mean
  error of 0.197.
- More data helps for long logs: with 200-step logs, pooling 2, 8 and 24
  segments gave transition errors of 0.185, 0.027 and 0.018. With 50-step
  logs it did not help uniformly (0.144, 0.220 and 0.122).

**Why "converged" is not "recovered".** EM stops when the likelihood stops
improving, at a local maximum. Under noisy emissions, many different
parameter sets explain the reports almost equally well (weak
identifiability), so the stopping point can be far from the truth. The
initial distribution has the largest error because each sequence gives only
one sample of its start state (24 sequences in a fit) **(my reading)**.

### E3. How much do robots observe? (M1)

**Setup.** Patrolling fleets of 4, 8 and 16 robots; report radius 0, 1 and
2; both maps; 5 seeds; noise 0; dropout 0.1.

- A segment is eligible for a report in only 0.28–6.4% of segment-ticks.
- About 90% of eligible reports arrive, as the 10% dropout prescribes.
- Learned-HMM accuracy over all segments rises from 45.7–45.8% (sparsest)
  to 47.9% (Map 1) and 47.1% (Map 2) at best. The prior gets 45.6–45.7%.

**Why.** A handful of robots sees a few segments each, out of more than
1,200. Most beliefs sit at the prior most of the time. "The filter cannot
create information that sensing does not collect."

### E4. How do the learners train? (M2)

- All nine runs (3 learners × 3 seeds) completed 1,000 episodes of 700
  ticks on the 6×6 map.
- Both neural learners first learned to wait: at episode 50 they waited in
  about 91.5% of decisions where an assignment was possible. By episode
  1,000 the rate was 0.43% (DQN) and 0% (Double DQN).
- Validation reward approached the greedy baselines, but not monotonically,
  and the training seeds disagreed. Selected checkpoints came from episodes
  300 to 1,000. The final checkpoints scored 202 to 302 reward units below
  the selected ones.
- On the validation seeds, tabular Q and DQN even scored above risk-aware
  greedy (−2,465.8 and −2,642.2 against −2,663.0). This margin came from
  picking the best of 20 checkpoints per run. It did not carry over to
  held-out seeds.

**Why this matters.** Validation selection, not stable convergence,
produced the retained policies. Picking the maximum of many noisy scores
overstates quality (a selection effect, sometimes called the winner's
curse). That is why held-out seeds are the real test.

### E5. Learned against greedy on held-out seeds (M2)

**Setup.** Selected checkpoints run without exploration or updates. 5
held-out task seeds × 3 maps (small, Map 1, Map 2) × 2 loads × 11 policies
(2 greedy rules + 9 trained checkpoints) = 330 episodes. Learned results
average the three training repeats within each task seed. All 330 episodes
completed the window; 227 ended with unfinished tasks, which count as
backlog. Big-map runs transfer the small-map checkpoints without retraining.

**Light load.** Every policy's throughput stayed close to the arrival rate.
DQN and Double DQN still had larger backlog areas than both greedy rules.

**Heavy load:**

| Heavy load | Nearest | Risk-aware | Tabular Q | DQN | Double DQN |
|---|---|---|---|---|---|
| Throughput, small (0.22) | .2097 | .2080 | .2084 | .2076 | .2069 |
| Throughput, Map 1 (0.05) | .0170 | .0173 | .0170 | .0118 | .0137 |
| Throughput, Map 2 (0.05) | .0160 | .0153 | .0160 | .0113 | .0143 |
| Backlog, small | 2,826.0 | 2,491.6 | 2,696.5 | 2,957.9 | 3,304.5 |
| Backlog, Map 1 | 7,724.6 | 7,620.0 | 7,766.5 | 8,365.9 | 8,144.8 |
| Backlog, Map 2 | 8,087.0 | 8,126.2 | 8,087.0 | 8,617.5 | 8,371.5 |

- DQN's backlog minus risk-aware greedy: +466 (95% CI [231, 701]) on the
  small map, +746 ([492, 933]) on Map 1 and +491 ([328, 674]) on Map 2.
  Positive for all five seeds each time (p = 0.0625).
- Tabular Q stayed close to nearest greedy and beat it on the small map,
  but it did not beat risk-aware greedy.
- Decision replays: DQN chose a different robot than nearest greedy in
  about 40.5% of assignable light-load contexts and 15.3% of heavy-load
  contexts. Double DQN waited in 9.2% of assignable heavy-load contexts and
  had the largest small-map backlog (an association, not a proven cause).
- The service-time trap: on Map 1, DQN's mean service time (269.5 ticks)
  is below nearest (282.8) and risk-aware greedy (281.1), only because DQN
  completed fewer tasks.

**H2 is not supported.**

**Three plausible reasons, none isolated by an ablation.**
1. The reward charges all unfinished work at every tick. One assignment
   changes the return very little compared with the noise from arrivals and
   congestion (weak credit assignment).
2. The budget is small: 1,000 episodes, four robots, a 6×6 map, and the
   selected policies still vary across training seeds.
3. On the big maps, the distance feature d/(d+20) saturates (0.33 at
   d = 10, 0.83 at d = 100, 0.91 at d = 200), so it compresses the
   differences that greedy rules use directly.

DQN also loses on its own training map, so transfer is not the only cause.

### E6. Planners under live congestion (M3)

**Setup.** One-shot episodes (every robot goes from its start to its goal)
under live hidden congestion. 10 instances × 2 maps × k in {4, 8}; seven
planner/risk rows; 1,000-tick cap; 20 instances per row.

| Planner | Risk | Done | SOC/LB | ms/call | Blocked |
|---|---|---|---|---|---|
| **k = 4** | | | | | |
| CA* | none | 20 | 1.474 | 22.0 | 126.4 |
| WHCA* | none | 20 | 1.470 | 19.2 | 125.6 |
| WHCA* | HMM | 20 | 1.346 | 19.9 | 88.3 |
| WHCA* | oracle | 20 | 1.364 | 19.5 | 88.6 |
| Windowed ECBS | none | 20 | 1.465 | 12.5 | 126.0 |
| Windowed ECBS | HMM | 20 | 1.341 | 12.5 | 88.2 |
| Windowed ECBS | oracle | 19 | 1.353 | 12.7 | 88.2 |
| **k = 8** | | | | | |
| CA* | none | 20 | 1.492 | 60.7 | 236.0 |
| WHCA* | none | 20 | 1.495 | 38.1 | 238.1 |
| WHCA* | HMM | 20 | 1.402 | 39.0 | 180.1 |
| WHCA* | oracle | 20 | 1.398 | 38.3 | 162.8 |
| Windowed ECBS | none | 20 | 1.463 | 17.4 | 235.0 |
| Windowed ECBS | HMM | 19 | 1.374 | 18.7 | 183.8 |
| Windowed ECBS | oracle | 19 | 1.357 | 18.5 | 165.1 |

- Without risk, the three planners' costs were within 1.6% of one another,
  and most instances were identical. On these big maps, 4 to 8 robots
  rarely meet, so the planners find nearly the same paths. They differ in
  how much work they do.
- Windowed ECBS planned fastest per call. This ranking reflects our Python
  code; for example, WHCA* recomputes a distance map for each robot and
  call.
- β = 0.3 with live M1 risk lowered WHCA*'s sum of costs by 8.2% for 4
  robots (lower on 18 of 20 instances, p = 0.0004) and by 6.3% for 8
  robots (17 of 20, p = 0.0026). It cut blocked entry attempts by 30% and
  24% and delays by 19–22%.
- The oracle gave no detectable further gain at this weight: oracle minus
  HMM was +6.5 steps [−5.9, 20.2] and −2.8 [−19.9, 13.9]. Plausible reason:
  robots sense only nearby segments, and a small weight changes only local
  choices.
- Windowed ECBS's only failures: three episodes on one Map 1 instance,
  where its 25-node high-level cap returned no window in 214–380 calls and
  the last robot made no progress for 820–829 ticks.

**H3 is contradicted.** CA* had the highest time per call and finished
every E6 episode. Windowed ECBS was cheapest per call and delayed robots as
often as the others.

### E7. Sensitivity and the high-β failure (M3)

**One factor at a time** (8 robots, 10 paired instances, 160 live
episodes):
- Commit interval h = 2 or 4 cut total planning time by 23–40%; the sum of
  costs changed by at most 3.2% (not distinguishable).
- Window w = 16 raised WHCA* time per call by 51%.
- ECBS weights ω = 1.1 and 1.2 made decisions identical to ω = 1.5.
- The risk weight β is the sensitive knob: β = 1 changed cost by at most
  0.9%; β = 2 raised it by 27% (WHCA*) and 30% (ECBS) on all 10 instances
  (p = 0.002); β = 5 left 1 and 3 of 10 runs capped, and finished runs cost
  173% and 206% more.

**Proposition 1: why large β stalls rolling windows.**

*Intuition.* The window charges risk for cells inside the window. The
terminal distance d_G charges nothing for risk. So a robot can keep a risky
crossing just beyond its window: it pays a little for waiting or dithering
now, and avoids paying β·ρ for the crossing. At the next replan the same
calculation repeats. It is like procrastination: every day, "tomorrow"
looks cheaper.

*Statement.* One robot; a fixed risk map ρ with values in
[ρ_min, ρ_max]; any window w; any commit interval 1 ≤ h ≤ w; any wait
penalty η_W ≥ 0. Let V(x) be the optimal window cost from cell x. If

```
δ = 1 − β (ρ_max − ρ_min) > 0,
```

rolling execution of optimal windows reaches the goal within about
V(x_0)/δ steps and then stays there.

*Proof sketch (a potential-function argument).*
1. Execute the first h steps of an optimal window from x.
2. From the new cell, build a feasible window: the remaining steps of the
   old plan, followed by h extra steps. Each extra step is a free wait at
   the goal, or a step along a shortest path to the goal.
3. Each executed step cost at least 1 + β·ρ_min. Each extra step costs at
   most 1 + β·ρ_max and reduces d_G by 1, so its net cost is at most
   β·ρ_max.
4. So V(new) ≤ V(old) − h(1 + β·ρ_min) + h·β·ρ_max = V(old) − h·δ.
5. V ≥ 0, so V cannot fall forever: the robot reaches the goal, where
   waiting is free. The WHCA* adapter prefers a goal-reaching window when
   one exists; its plan cost then falls by at least one per step, so the
   same conclusion holds.

*Scope.* The condition is sufficient, not necessary. It covers neither
other robots nor risk that changes between calls.

*Evidence (static replication of the historical failure).* On the fixed
risk snapshots of ten historical two-robot instances, ρ_max − ρ_min ≈ 0.96.
So δ > 0 for β ≤ 1 and δ < 0 for β in {2, 5}.
- All 80 window runs inside the condition finished. 76 of the 80 outside
  entered proven cycles of the deterministic controller.
- Each of the 126 stuck robots also cycles when replayed alone with the
  same risk, and reaches its goal alone without risk. So the risk costs
  alone cause the cycles.
- The wait penalty changes only their form: with η_W = 0 most cycles hold
  robots still; with η_W = 1.3 all of them move robots back and forth.
- Windowed ECBS fails exactly like WHCA*. The fault is the window
  objective, not either search.
- Full-trip ECBS, whose objective must eventually pay for every risky cell
  on its route, finished all 40 runs with only a 3% higher sum of costs at
  β = 5.
- The integrated default β = 0.3 gives δ ≥ 0.7 for any risk in [0, 1].
  Live risk changes between calls, so the proposition explains the failure
  mode but does not guarantee completion in the live system.

### E8. How close to optimal? (M3)

**Setup.** 500 instances (100 for each k = 2 to 6) on dense 12 × 24 crops
of the maps, with β = η_W = 0 (no risk). CBS is the optimal reference with
a 5,000-node cap.

| k | CBS solved | Int. | CA* | WHCA* | Windowed ECBS | Full-trip ECBS |
|---|---|---|---|---|---|---|
| 2 | 100 | 4 | 100 (1.012) | 95 (1.001) | 100 (1.002) | 100 (1.000) |
| 3 | 100 | 16 | 100 (1.021) | 98 (1.050) | 96 (1.001) | 100 (1.002) |
| 4 | 98 | 20 | 99 (1.023) | 93 (1.046) | 92 (1.003) | 100 (1.005) |
| 5 | 96 | 26 | 95 (1.031) | 92 (1.068) | 88 (1.005) | 100 (1.004) |
| 6 | 91 | 32 | 93 (1.040) | 82 (1.068) | 77 (1.008) | 100 (1.008) |

Each cell gives instances finished and, in brackets, the mean cost over
the CBS optimum where both finished. "Int." counts CBS-solved instances
whose optimum exceeds the free-flow bound, that is, instances where robots
really must interact.

- When they finish, all planners are near optimal (mean ratio at most
  1.068), partly because few instances need interaction (32 of the 91
  CBS-solved instances with six robots).
- Completion separates the planners. The rolling planners entered proven
  controller cycles even without risk: WHCA* failed on 18 and windowed ECBS
  on 23 of the 100 six-robot instances.
- Five WHCA* cycles involve only two robots meeting head-on in a one-cell
  corridor while their first priority alternates every tick. CBS solved
  those instances.
- Full-trip ECBS (ω = 1.5) solved all 500, including the 15 that CBS could
  not solve within its node cap, and never exceeded its bound.
- CA* failures (up to 7 with six robots) are prioritized plans that found
  no path: prioritized planning is incomplete.

### E9. Does risk information help the full system? (all modules)

**Setup.** The full loop with 4 robots, risk-aware greedy assignment
(α = 5) and rolling WHCA* (w = 8, h = 1, β = 0.3) on both maps. Two loads
(λ = 0.005 and 0.05). Ten held-out seeds. Three conditions that change only
the risk supplied to assignment and routing:
- **No risk:** ρ = 0 everywhere. Risk-aware greedy becomes nearest greedy;
  the planner keeps its wait penalty.
- **HMM risk:** the M1 estimate.
- **Oracle:** the current hidden state (risk 1 if not free, 0 if free),
  for evaluation only.

Each episode: 100 warm-up and 600 measured ticks; arrivals continue; no
drain. Trace hashes confirmed identical arrivals and congestion in all 40
matched groups. All 120 episodes finished their windows: 37 served every
task and 83 ended with unfinished tasks. No measured tick had a committed
collision or a planning failure; execution rules blocked 21 conflicting
moves; the stall indicator fired twice in 120 episodes.

**Capacity.** The higher load is far beyond what four robots can serve: in
every condition, 30.1 tasks arrived per measurement window but only
9.2–10.2 were completed, so the backlog grew by about 20 tasks. At the
lower load, 2.3–2.6 of 2.8 arrivals were completed.

**Higher load (means of ten seeds):**

| Map, risk | Throughput (per 100 ticks) | Backlog area | Service | Blocked | Delays | ms/tick |
|---|---|---|---|---|---|---|
| Map 1, none | 1.60 | 8,834.1 | 282.1 | 535.0 | 164.5 | 14.3 |
| Map 1, HMM | 1.70 | 8,677.9 | 277.8 | 462.1 | 153.0 | 15.1 |
| Map 1, oracle | 1.67 | 8,865.2 | 294.2 | 456.6 | 142.7 | 14.5 |
| Map 2, none | 1.53 | 9,409.9 | 322.7 | 597.1 | 163.2 | 24.5 |
| Map 2, HMM | 1.57 | 9,125.6 | 298.2 | 427.0 | 145.3 | 25.9 |
| Map 2, oracle | 1.65 | 9,102.2 | 305.1 | 392.4 | 115.8 | 25.0 |

**HMM risk against no risk.**
- Throughput: no detectable change. +0.10 tasks per 100 ticks on Map 1
  (95% CI [−0.07, 0.27]) and +0.03 on Map 2 ([−0.08, 0.13]). The lower
  load showed no detectable change either.
- Blocked entry attempts: −14% (Map 1) and −28% (Map 2). Delays: −7% and
  −11%. Fewer on all ten seeds in each case (p = 0.002).
- Map 2 only: backlog area −3.0% (10 of 10 seeds, p = 0.002) and service
  time −24.6 ticks ([−38.6, −8.4]; 9 of 10, p = 0.02). On Map 1 these were
  not distinguishable from zero.
- Lower load: only Map 2 changed (blocked −30%, p = 0.04; delays −18%,
  p = 0.008).
- Cost: 0.8–1.5 ms more planning per tick at the higher load, about 6%.

**Why no throughput gain?** On Map 2, HMM risk removed about 188 lost
robot-ticks per episode (blocked attempts plus delays: 170.1 + 17.9). That
is 7.8% of the 2,400 measured robot-ticks (4 robots × 600 ticks). Even if
all of it became useful travel, it would buy about 0.7 more completions per
window. Risk-aware routes may also be longer, an offset E9 does not measure.

**Why does a "near-prior" map still help?** Task-driven sensing observed
only 0.62–0.83% of segment-ticks in every condition, and risk information
changed this by at most 0.03 percentage points. So map-wide beliefs stayed
near the prior. Yet the estimate prevented most blocked entries. Plausible
reading: reports arrive exactly where robots are about to move, so local
accuracy matters more for routing than map-wide accuracy.

**The oracle is not an upper bound.**
- Against HMM risk, it cut delays further (by 7% on Map 1 and 20% on Map 2;
  p = 0.11 and 0.002) and blocked attempts by 8% on Map 2.
- Its throughput and backlog differences from HMM risk were not
  distinguishable from zero.
- HMM risk achieved 83–93% of the oracle's cut in blocked attempts, but
  only 38–53% of its cut in delays.
- On Map 1, the oracle's service time was 16.4 ticks longer than HMM's
  ([3.0, 30.7]; 8 of 10 seeds).
- Plausible reason: a current-state snapshot is not a forecast. Congestion
  changes while a robot travels, and sharper risk can steer assignments and
  routes toward choices that age badly. **(My calculation** supports the
  plausibility: free spells last about 5 ticks and blocked spells about 3,
  and after 10 ticks the current state predicts almost nothing.)

So the paper reads oracle differences as sensitivity to information, not as
the "cost of uncertainty" that H4 proposed to measure. **H4 is not
supported.**

**Focused heavy-load cases** (36 episodes, 2 seeds per map, one factor at a
time from the HMM configuration; descriptive only):
- Windowed ECBS matched WHCA*'s mean throughput and its backlog area within
  0.3% while planning 42–45% faster per tick.
- DQN (averaged over its three checkpoints) completed 28–29% fewer tasks
  than risk-aware greedy on both maps, consistent with E5.
- Risk placement: with HMM risk only in assignment, blocked attempts were
  28–42% higher than with risk in both modules; with risk only in routing
  they were within 2–6%. **Routing risk, not assignment risk, removes
  blocked entries.**
- Routing-only risk equals nearest greedy by construction (risk-aware
  greedy with zero risk ranks robots by distance alone), and the two
  variants' outputs matched exactly.
- A planner-only oracle gave no consistent gain.

---

## Part H. Verdicts, lessons, limitations and next steps

### H1. The four hypotheses

| | Hypothesis | Outcome and evidence |
|---|---|---|
| H1 | Filtering beats last observation and the prior, by more as reports get sparser and noisier | **Not supported.** Known-parameter filtering is robust and best calibrated, but its gain is not monotone; the learned filter falls below the prior at noise ≥ 0.5 (E1, E2) |
| H2 | DQN beats nearest and risk-aware greedy under heavy load | **Not supported.** DQN has more backlog than risk-aware greedy on all three maps, for all five seeds on each (E5); the focused E9 cases agree |
| H3 | CA* is fastest but fails most as k grows; windowed ECBS gives the fewest delays at the highest planning cost | **Not supported.** Windowed ECBS is fastest per call with equal delays; CA* finished every E6 episode; completion, not cost, separates planners on dense instances (E6, E8) |
| H4 | The risk map raises throughput over no risk; the oracle gap measures the cost of uncertainty | **Not supported.** HMM risk cut blocked entries by 14–28% and delays by 7–11% at the higher load, but throughput did not change detectably; the oracle did not dominate the estimate (E9) |

### H2. Where the methods succeed and fail

- **Estimation.** HMM filtering succeeds when its parameters are right and
  reports carry state information. It fails in two ways: Baum–Welch can
  converge to wrong parameters under noisy emissions (then the learned
  filter is worse than ignoring reports), and sparse sensing limits every
  estimator.
- **Assignment.** The neural learners lost their early tendency to wait and
  approached the greedy baselines, but none beat them on held-out seeds.
  Greedy rules encode the dominant structure, short pickup distance,
  directly. The learners had to discover it from a delayed, noisy return,
  and validation selection overstated their quality.
- **Routing.** Small risk weights used local estimates well (fewer blocked
  entries, 6–8% lower executed cost). Large weights exposed a structural
  flaw of finite windows, which Proposition 1 explains and full-trip
  planning avoids. Dense corridors produced controller cycles even without
  risk; aggregate cost ratios hide them, small exact references expose them.
- **System.** Risk information helped locally (fewer blocked entries and
  delays) but did not raise throughput under an overload that four robots
  could not serve. The current-state oracle was not an upper bound. Routing
  risk, not assignment risk, prevented blocked entries.

### H3. Lessons by module (from the paper)

- **M1:** a converged EM fit is not a recovered model. Validation
  likelihood, state-ordering checks and known-parameter baselines separate
  filtering from learning.
- **M2:** a learned policy must beat the strongest simple rule on held-out
  seeds, and backlog must accompany completed-task latency.
- **M3:** an objective can cause failures that a correct search faithfully
  reproduces. Analysing the window objective, not the search code,
  explained the high-β failure.
- **Overall:** testing explanations, not only outcomes, was the main lesson.

### H4. Limitations (say them before someone asks)

1. The congestion process is synthetic. Segment chains evolve
   independently; the sensor is a categorical emission matrix; no real
   warehouse data.
2. Congestion does not react to robots. Robots change only what is observed.
3. Small fleets: four robots in E4, E5 and E9; at most eight in the routing
   studies (six in E8). Grid moves, no kinematics.
4. The integrated studies use an earlier dense-trained M1 model, not a
   model learned from their own sparse reports. Assignment policies transfer
   from the small map without retraining.
5. Few independent units: five seeds in E1 and E5, 10–20 instances in E6
   and E7, ten seeds per map in E9 and two in its focused cases. Intervals
   are descriptive and tests are unadjusted.
6. Runtimes describe our Python code, not optimized planners.
7. The stall indicator is not a deadlock proof. Proposition 1 covers one
   robot with fixed risk. The oracle reveals only the current state; it is
   neither an optimal scheduler nor an upper bound.
8. Risk is P(not free), so congested and blocked cells weigh the same.

### H5. What changed from the proposal

| Proposal | Final project | How to explain it |
|---|---|---|
| Coupled HMM as an M1 stretch goal | Not implemented | Stretch goal; we chose a rigorous evaluation of the core; independence is a stated limitation |
| DQN trained first with fast CA* routing, then with the full system | All training inside the full shared simulator (sparse HMM sensing, hidden delays, rolling WHCA*) | The paper states that it is not independent-motion pretraining |
| Slow ECBS: fall back to WHCA* | No silent fallback; a failed window is recorded as a planning failure | So failures are measured, not hidden |
| DQN against greedy "across λ, k and congestion levels" | Two loads, k = 4, three maps | Bounded compute budget (12 runner-hours planned) |
| "Deadlocks" as a metric | Stall indicator plus proven cycles in deterministic replays | A stall is a diagnostic; a repeated state in a deterministic controller is a proof of a cycle |

### H6. Next steps (from the paper)

1. A risk-aware terminal cost for rolling windows (fixes the cause behind
   Proposition 1's failure mode).
2. Assignment learning with a richer state and a longer budget.
3. System loads near capacity, where saved robot-ticks can become
   completions.
4. Validation on real sensor data.

**Status (from `docs/completion_plan.md`):** all nine studies ran once on
held-out seeds; the 12-page draft builds; 413 tests pass; the fresh-clone
check and the number check pass. Remaining: each author confirms their
contribution statement, final paper edits, tag/merge/push, and submission
on Canvas by 15 December.

---

## Part I. Code map of the whole repository

### I1. Folders

| Folder | What it holds |
|---|---|
| `src/mapf_warehouse/` | The Python package (about 11,800 lines) |
| `configs/experiments/` | Frozen JSON configs; `protocol.json` holds the seed splits and measurement windows |
| `data/movingai/` | The two warehouse maps and their 25 scenario files each |
| `results/paper/` | Frozen held-out results per study (m1, m2, m3, e9, drop03 pilots) |
| `results/` (other folders) | Older pre-drop evidence, kept for traceability; the paper supersedes it |
| `paper/` | `main.tex`, `references.bib`, `figures.py`, `check_numbers.py`, `build.py`, the AAAI-27 kit in `vendor/` |
| `poster/` | The 12-slide poster deck and speaker notes |
| `docs/` | Methods records (`m1_experiments.md`, `m2_experiments.md`, `m3_experiments.md`, `system_experiments.md`), drop acceptance records, the completion plan, this guide and the interactive viva guide (`docs/viva/index.html`) |
| `tests/` | 36 test files, 413 tests |
| `examples/` | Older scripts from before the drops; the paper's studies run through `python -m mapf_warehouse.experiments` instead |
| `scripts/fresh_clone_check.sh` | The release check |

### I2. The package, folder by folder

| Package folder | Files and role |
|---|---|
| `models/` | `warehouse.py` (`Warehouse`: grid, `is_valid()`, `get_neighbors()`), `agent.py` (`Agent`: ID, start, goal) |
| `benchmarks/` | `movingai.py` (map and scenario loading, E8 instance sampling), `aisle_segments.py` (segment rule and validator) |
| `probabilistic/` | M1: `hmm.py`, `filter.py`, `baum_welch.py`, `baselines.py`, `robustness.py`, `io.py`, `metrics.py` |
| `integration/` | `risk_map.py` (one filter per segment, cell risk), `controller.py` (wrappers that pass risk to planners) |
| `simulation/` | `environment.py` (hidden chains and sensing each tick), `congestion_generator.py`, `task_generator.py` (Poisson tasks), `progress.py` (stall monitor), `deadlines.py` (time limits), `random_seeds.py` (`derive_seed`) |
| `assignment/` | M2 plus the integrated loop: `environment.py` (`TaskAssignmentEnvironment`, which runs one full tick), `baselines.py`, `q_learning.py`, `dqn.py`, `double_dqn.py`, `state.py` |
| `algorithms/` | M3: `conflicts.py`, `distances.py`, `astar.py`, `risk_aware_astar.py`, `prioritized_planning.py`, `whca_star.py`, `cbs.py`, `ecbs.py` (plus unused `pbs.py`, `pure_whca_star.py`) |
| `experiments/` | The harness (`__main__.py`, `config.py`, `runner.py`, `storage.py`, `statistics.py`, `analysis.py`, `plotting.py`, `profiles.py`) and the studies (`m1_*`, `m2_*`, `m3_*`, `system_study.py`, `system_report.py`) |
| top level | `visualization.py`, `animation.py` (demos) |

### I3. Who calls whom in one E9 tick

```
experiments/runner.py           builds the environment and loops over 700 ticks
 └─ assignment/environment.py   TaskAssignmentEnvironment.step(action)
     ├─ policy (assignment/baselines.py or dqn.py) chose the action from decision_context()
     ├─ simulation/environment.py   step(): advance hidden chains, find reporters,
     │    └─ integration/risk_map.py     RiskMap.update() → probabilistic/filter.py HMMFilter
     ├─ algorithms/whca_star.py      plan_whca_window(): rolling WHCA* (or ECBS) with risk
     ├─ _resolve_execution()         blocked, delays, swaps, contention
     ├─ simulation/task_generator.py new Poisson arrivals
     └─ simulation/progress.py       stall monitor
 └─ runner records per-tick metrics and trace hashes; storage.py writes results
```

### I4. Commands worth knowing

```bash
uv sync
```

```bash
uv run pytest -q -p no:cacheprovider
```

```bash
uv run ruff check .
```

```bash
uv run python -m mapf_warehouse.experiments e9 --smoke
```

```bash
uv run python paper/check_numbers.py
```

```bash
uv run python paper/figures.py
```

The smoke runs take seconds and write fresh folders under `results/paper/`.
The other smoke names are `system`, `assignment`, `routing`, `sensing`,
`m1`, `m2` and `m3 --plot`. The README lists the report-rebuild commands for
each study.


---

## Part J. The presentation: what to say

### J1. The message to repeat

> We asked whether robots that estimate hidden congestion can assign tasks
> and plan routes better than simple rules. Mostly they could not, and in
> each case we can show why.

Then add what did work: the known-parameter filter is the best calibrated
estimator; a small risk weight cuts executed path cost by 6–8%; in the full
system the risk map cuts blocked moves by 14–28%.

### J2. The 30-second version

"We simulate a warehouse where aisle congestion is hidden, and robots only
see noisy reports from aisles right next to them. Three modules: an HMM
estimates congestion, reinforcement learning assigns tasks, and multi-agent
search plans collision-free routes. We tested four hypotheses on held-out
seeds, and none held as stated. The interesting part is why: a converged EM
fit is not a correct model; DQN never beat a greedy rule; large risk weights
make rolling-window planners stall, and we prove when; and in the full
system, the risk map cut blocked moves by 14 to 28% but did not raise
throughput."

### J3. If you have only two minutes

Use four slides: 1 (the question), 3 (the loop), 10 (the full system) and
11 (the verdicts). Say the J2 text, point at the loop, give the E9 numbers
and the reason for no throughput gain, and finish with the one-sentence
lesson.

### J4. Slide by slide (the 12-slide poster, read left to right, top to bottom)

**1. Title.**
- Say: "Can robots that estimate hidden aisle congestion assign tasks and
  plan routes better than simple rules?"
- Name the three modules and owners.
- Bridge: "First, what makes this hard."

**2. The problem.**
- Three uncertainties: when tasks arrive, which aisles are congested, and
  how little the robots see.
- Number: robots saw under 1% of segment-ticks; 10% of reports drop.
- Subtle point: congestion does not depend on robots, but robot positions
  decide what gets observed.
- Bridge: "Here is how the pieces connect."

**3. System loop.**
- Walk one tick: assign, congestion advances, nearby robots report, M1
  updates, M3 replans and commits one move, execution applies blocks and
  delays.
- Define risk: the probability a cell is not free.
- Say the visibility rule: the true state is only for simulation and
  evaluation; the oracle is an evaluation tool.

**4. Methods and baselines.**
- "Every method must beat a simple baseline on held-out seeds."
- Validation seeds pick settings; held-out seeds run once from committed
  code; paired bootstrap intervals and sign tests.

**5. M1 filter (E1).**
- Numbers: 58.4% against 46.2% for the prior; ECE 0.03 against 0.20 for
  holding the last report.
- Explain: the filter lets old reports fade toward the prior; holding the
  last report stays confidently wrong.
- Then the warning: the learned filter collapses to 22% with uninformative
  reports. H1 is not supported because the gain is not monotone.

**6. M1 limits (E2, E3).**
- "Converged is not recovered": transition error 0.019 at noise 0, 0.260 at
  noise 0.5, although that fit converged.
- Coverage: only 0.28–6.4% of segment-ticks can be reported; accuracy rises
  from about 45.7% to at most 47.9% against 45.6–45.7% for the prior.
- Line to say: "The filter cannot create information that sensing does not
  collect."

**7. M2 assignment (E4, E5).**
- Learners first learned to wait (91.5% of possible assignments at episode
  50), then caught up with greedy on validation.
- Held-out heavy load: DQN backlog +466, +746 and +491 task-ticks against
  risk-aware greedy, worse on all five seeds on every map.
- Three plausible causes; also mention the service-time trap.

**8. M3 routing (E6, E8).**
- Without risk the planners cost the same (within 1.6%); windowed ECBS was
  fastest in our code.
- β = 0.3 with HMM risk: cost −8% and −6%, blocked entries −30% and −24%.
- Against the CBS optimum, finished plans were within 6.8% on average;
  full-trip ECBS solved all 500.
- H3 is contradicted: CA* was slowest per call and finished every E6 run.

**9. High-β failure (E7).**
- Start with the procrastination intuition, then the δ condition.
- 80 of 80 runs finished inside the condition; 76 of 80 cycled outside.
- The fault is the window objective, not the search: WHCA* and windowed
  ECBS fail the same way; full-trip ECBS finishes.

**10. Full system (E9).**
- Blocked −14% and −28%; delays −7% and −11%, on all ten seeds; no
  detectable throughput gain.
- Why: 30 tasks arrive per window and about 10 are served; the 7.8% of
  robot-ticks saved buys under one completion.
- HMM achieved 83–93% of the oracle's cut in blocked entries; the oracle is
  a snapshot, not a forecast, so it is not an upper bound.

**11. Verdicts.**
- All four hypotheses not supported as stated; read the table.
- Close with the one-sentence lesson.

**12. Plan.**
- Experiments are frozen; 413 tests; fresh-clone and number checks pass.
- Remaining: contribution statements, final edits, release, submission by
  15 December.
- Beyond the course: risk-aware terminal cost, richer RL state, loads near
  capacity, real sensor data.

### J5. How to talk about negative results

- Lead with the question and the mechanism, not with "it failed".
- Use the paper's precise wording: "not supported as stated".
- Show that each failure has a mechanism: wrong learned parameters (E2),
  missing information (E3), a selection effect (E4), an objective flaw
  (Proposition 1), overload (E9).
- Point out what worked, with numbers (J1).
- If asked "so did the project fail?": "No. The brief asks when methods
  succeed and when they fail. We answer both with held-out evidence, and we
  can explain each failure."

### J6. Words to use and words to avoid

| Avoid | Say instead | Why |
|---|---|---|
| "significant" | "detectable", "the interval excludes zero", "all ten seeds" | Tests are exploratory and unadjusted |
| "deadlock" | "stall" (the indicator) or "proven cycle" (E7, E8) | The stall indicator is not a proof |
| "the oracle is the upper bound" | "a current-state oracle" | It is not an upper bound |
| "DQN learned nothing" | "DQN stopped waiting and approached greedy, but did not beat it on held-out seeds" | Accurate |
| "ECBS is faster" | "faster in our Python implementation" | Runtimes are implementation-specific |
| "windowed ECBS is bounded-suboptimal" (alone) | "bounded on the window objective only" | The bound does not cover executed cost |
| "the HMM learned real congestion" | "synthetic congestion" | No real data |
| "risk = expected delay" | "risk = probability that the cell is not free" | That is the definition |
| "proved the planner always finishes" | "proved arrival for one robot with fixed risk when δ > 0" | Scope of Proposition 1 |

### J7. If the three of you share the talk

A natural split: Adithya presents slides 1–3, 5 and 6; Soham presents 4 and
7; Minseong presents 8 and 9; everyone shares 10–12. Everyone should be able
to give the 30-second version and explain slide 10, because the system
result is joint work.

### J8. Before the session

- Follow `poster/README.md` to export and print; check slides 2, 3, 5, 7,
  9, 10 and 12 in the deck before printing (the preview did not draw some
  arrows, icons and figures).
- Learn the "Numbers to know" box in Part G.
- Practise the 30-second version aloud until it takes 30 seconds.
- Practise ten questions from Part K with a teammate.

### J9. How to explain each figure

Before you quote a number from a figure, say what the axes and the marks
mean.

**Figure 1 (information flow, slide 3).** Boxes are the simulator parts and
the modules; arrows show who gives what to whom. Point at the dashed arrow:
the oracle replaces the M1 estimate with the current hidden state, for
evaluation only.

**Figure 2 (E1 accuracy, slide 5).** Five panels, one per emission-noise
level (0 to 1). In each panel the x-axis is the probability that a report
is missing (0 to 0.75), the y-axis is accuracy, and each line is one
estimator (mean of five seeds). How to walk through it:
- Noise 0: the known filter, the learned filter and last observation all
  start near 0.78 and fall as reports go missing; last observation falls
  fastest (0.55 at 0.75). The prior is flat near 0.46.
- Noise 0.25: the known filter stays on top; last observation drops lower.
- Noise 0.5 and 1: the learned filter (orange) falls below the flat prior;
  at noise 1 it ends near 0.22. Last observation sits on the prior line
  (the caption says they coincide from noise 0.5).
- The known filter never goes below the prior. Point at this: the filter is
  sound; learning is the weak link.

**Figure 3 (E4 learning curves, slide 7).** Left: validation reward against
training episodes. Right: the wait rate when an assignment was possible.
Lines average three training seeds; shaded bands span their minimum and
maximum (they are not confidence intervals). Dashed and dotted lines are
the greedy baselines. How to walk through it:
- DQN and Double DQN start near −23,000 because they wait most of the time
  (right panel, about 0.92), so the backlog grows.
- By about episode 400 they reach the greedy level, then fluctuate; the
  wait rate falls to about zero, with spikes late in training.
- Tabular Q is flat at the greedy level from the start: unvisited table
  entries are zero, and when all scores tie the candidate order favours
  nearest greedy.

**Figure 4 (E7 high-β failure, slide 9).** Three panels: WHCA*, windowed
ECBS and full-trip ECBS. Columns are the risk weight β (0, 1, 2, 5); rows
are the wait penalty η_W (0 and 1.3). Each cell says how many of 10 runs
finished. The dashed line marks where β(ρ_max − ρ_min) reaches 1. How to
walk through it:
- Left of the line, both window planners finish 10 of 10.
- Right of the line, they finish at most 1 of 10, with either wait penalty.
- Full-trip ECBS (only η_W = 0 is supported) finishes 10 of 10 everywhere.
- So the window objective, not the search, causes the failure.

**Figure 5 (E9 paired differences, slide 10).** Four panels: throughput,
backlog area, blocked entry attempts and movement delays. Rows are map and
load. Circles: HMM risk minus no risk. Squares: oracle minus HMM risk. Bars
are 95% bootstrap intervals over ten paired seeds. A bar that crosses zero
means "not detectable". How to walk through it:
- Throughput: every bar crosses zero.
- Blocked entries: the circles are clearly negative at the higher load
  (about −73 on Map 1 and −170 on Map 2).
- Delays: the circles are negative; at the higher load on Map 2 the oracle
  square is even further left (about −29), which is the "oracle cuts delays
  further" result.
- Backlog: only Map 2 at the higher load has a circle clearly below zero.

---

## Part K. Question bank with answers

Practise these aloud. Short answers first; add detail only if asked.

### K1. General questions

**What is the main contribution?**
A reproducible, modular study in which three AI methods interact through a
feedback loop under hidden congestion. We test four hypotheses on held-out
seeds, keep every failure, explain each one, and prove when rolling-window
planners with risk costs must reach the goal (Proposition 1).

**All four hypotheses failed. Did the project fail?**
No. The proposal stated the hypotheses as things to test, not assume. The
brief asks when a method succeeds and when it fails. We answer both, and
each negative result has a tested explanation, except DQN, where we give
plausible causes.

**Why synthetic data?**
Real warehouse congestion data are not public. Synthetic data let us know
the true state for evaluation and control noise and missingness exactly.
The cost is realism, which we list as a limitation.

**Why these maps?**
They are standard warehouse maps from the MovingAI MAPF benchmark (Stern et
al. 2019), so the routing setting is recognisable and reproducible. Map 1
has one-cell aisles, which stress routing.

**Why only four robots in the full system?**
The bounded compute budget, and at four robots the higher load is already
far beyond capacity. The routing studies go to eight robots, and E8 goes to
six with optimal CBS references.

**Why a centralized controller and not decentralized multi-agent RL?**
Warehouse fleets usually have a central dispatcher and a central planner;
our modules mirror that structure. Decentralized execution and multi-agent
RL were outside the scope.

**Is the whole problem a POMDP?**
Yes, from the controller's point of view: the congestion state is hidden
and observed through noisy, sparse reports. We do not solve the POMDP
exactly. M1 maintains a belief (a filtering step), and M2 and M3 act on a
projection of that belief (the risk map). The paper says explicitly that
M2's compressed features are not shown to be a Markov state.

**What would you do with more time?**
A risk-aware terminal cost for rolling windows; a richer RL state (for
example, belief features or a recurrent network) with a longer training
budget; loads near capacity; real sensor data; a coupled HMM for congestion
that spreads between aisles.

**What did each person do?**
Adithya: M1 (segment HMM, filtering, Baum–Welch, E1–E3). Soham: M2 (tabular
Q-learning, DQN, Double DQN, E4–E5). Minseong: M3 (CA*, WHCA*, windowed
ECBS, the CBS reference, E6–E8). The shared simulator, the integration
loop, the experiment harness and E9 are joint work.

**Did you use AI tools?**
Answer honestly. The course brief allows AI help with coding, as long as
the group implements a sophisticated algorithm itself (not just a call to
an LLM) and understands it. All algorithms are implemented in the
repository, and you can explain each of them from this guide.

### K2. Module 1 questions (your module: know these cold)

**Why an HMM and not a simpler estimator?**
Congestion is hidden, persists over time and is seen through noisy,
incomplete reports. An HMM models exactly that. It also predicts through
missing reports, which simple estimators cannot do.

**Why filtering, not smoothing or Viterbi?**
Control needs P(Z_t | reports up to t) now. Smoothing uses future reports,
which do not exist online. Viterbi returns one most likely path, not
probabilities; we need calibrated probabilities for risk.

**Why one HMM per segment, and why share parameters?**
Cells in one aisle piece share congestion and are reported together.
Sharing A, B and π across segments gives far more data per parameter. The
cost is the assumption that all segments behave alike.

**What does a missing report do?**
The filter runs only the predict step: b ← b·A. In Baum–Welch, a missing
report has emission likelihood 1, contributes no emission count, but its
tick still takes part in transition inference.

**What is the cost of the filter?**
O(|Z|²) per segment per tick: 9 multiply-adds. About 1,200–1,400 segments
per map, so about 11,000–13,000 operations per tick.

**Why scaling in forward–backward?**
Products of many probabilities underflow to zero on long sequences. The
code normalises α at each tick, stores the scale c_t, and gets the
log-likelihood as Σ log c_t. β is divided by the same scales.

**Why pseudocounts?**
They keep every probability positive, so no row becomes all zero and no
later likelihood becomes −∞. They act like a tiny Dirichlet prior (default
1e-6).

**Why random restarts, and how many?**
The likelihood is not concave in (π, A, B), so EM converges to local
maxima. Five restarts, each drawing π and every row of A and B from a
uniform Dirichlet.

**How do you pick among restarts without using the truth?**
The highest observation-only log-likelihood on a separate validation log,
among fits with a valid state ordering. The truth is used only afterwards
for error diagnostics.

**What is label switching, and how do you handle it?**
EM can return the states in any order. We name them by emissions: Free =
the state that most prefers "clear"; Blocked = the state that most prefers
"stuck"; Congested = the rest. A tie or a clash makes the fit unorderable.

**Why does "converged" not mean "recovered"?**
EM stops when the likelihood stops improving. Under noisy emissions many
parameter sets explain the reports almost equally well. The noise-0.5 fit
converged after 106 iterations with transition RMSE 0.260.

**Is the HMM identifiable?**
At best only up to a permutation of the states, and only when the
emissions separate the states well enough. At noise 1, reports are
independent of the state, so the transition matrix cannot be learned from
reports at all.

**Why did the learned filter fall below the prior?**
With uninformative reports, EM fits noise. The learned "Free" state need
not be the real Free state, so the filter's predictions can be
systematically wrong, worse than always guessing the most common state.

**Why can the known-parameter filter not fall below the prior?**
With correct parameters, the posterior's most likely state is the
Bayes-optimal guess given the reports. Ignoring the reports (the prior) is
one possible rule, so in expectation the filter is at least as accurate. At
noise 1 the update changes nothing, and the filter reduces to the prior's
prediction.

**Why is the initial-distribution error the largest in E2?**
Each sequence gives only one sample of its start state: 24 sequences means
24 noisy samples. (This is my reading, not a paper claim.)

**Why is last observation's log loss worse than the prior's?**
It holds an old report at full confidence. When the state has changed, it
gives the true state a very low probability, and −log of a small number is
large. The prior never gives any state a very low probability.

**Why risk = P(not free) and not expected delay?**
It is simple, it lies in [0, 1], it was the proposal's definition, and its
range is what Proposition 1 needs. The weakness: congested and blocked
cells weigh the same, although their effects differ.

**What risk does an unobserved segment have in the system?**
Its belief drifts to the model's long-run distribution: about 0.55 with the
model the system uses (my calculation).

**Why does the system use an earlier dense-trained model?**
The protocol froze it before the system studies for provenance, and E2/E3
show that learning from sparse, noisy reports is unreliable. E9 asks about
the value of risk information, not about learning.

**Could the system learn from its own sparse reports?**
Baum–Welch handles missing reports, so in principle yes. But robots observe
under 1% of segment-ticks, so most sequences are almost all missing and the
signal is weak (E3 shows the accuracy barely beats the prior).

**How many reports can a segment receive per tick?**
At most one: from the nearest eligible robot, with ties broken by robot ID,
after 10% dropout.

**Do robots cause congestion in your model?**
No. The hidden chain evolves independently of the robots. Robots only
change what gets observed. This is a stated limitation.

**What would a coupled HMM add?**
Congestion spreading between neighbouring aisles. A coupled HMM's joint
state grows exponentially with the number of coupled segments unless it is
factored. It was a stretch goal and was not implemented.

**Why three states?**
They match the execution rules: free (normal), congested (20% delay) and
blocked (cannot enter).

**What does "noise 0" mean?**
No added noise; the base sensor B still errs (a free segment reports
"clear" only 85% of the time). With every report present, the single-report
accuracy ceiling is about 78.7% (my calculation), and the filters reach
about 78%.

**Why did the filter's advantage not grow monotonically (H1)?**
At zero noise the gap over last observation widens with missingness,
because filtering lets stale reports decay. At noise 0.25 it narrows: with
noisier reports both estimators lean on the prior, so there is less for
filtering to add. (The first part is the paper; the second sentence is a
plausible reading, not a tested claim.)

### K3. Module 2 questions

**What is the action space?**
For the head task of the FIFO queue only: assign it to one of up to three
nearest idle robots (by A* pickup distance, ties by robot ID), or Wait. At
most one assignment per tick.

**Is this an MDP?**
Not exactly. Congestion is hidden and the features compress the state, so
the problem is partially observable. The paper uses value learning as an
approximate controller and claims no convergence guarantee. A belief-state
or recurrent (DRQN-style) input is a natural next step.

**Does the chosen action change the reward at that tick?**
No. U is counted after the assignment, and assignment only moves a task
from the queue to a robot. Actions affect reward only later, so credit must
flow through bootstrapping. This is one plausible reason learning is hard.

**What is the return?**
Minus the backlog area: the total time all tasks spend in the system during
the episode.

**How do you handle the 700-tick limit?**
A time-limit truncation is stored as non-terminal, so the bootstrap is
kept. Only a drained system at tick 700 is terminal. The phase tick/H is a
feature.

**Can the learner see the true congestion?**
No. It sees only the M1 risk estimate. The hidden state is used only in
execution, and oracle conditions are rejected for M2 studies. Tests check
that the policy state contains no truth.

**How is R_i computed?**
The sum of P(C) + P(B) along the A* shortest pickup path, excluding the
robot's cell and including the pickup. It is not the lowest-risk path. It
uses the belief from before this tick's sensing update.

**What is the network?**
Two small MLPs, each with one hidden layer of 32 ReLU units: a shared
candidate scorer (10 inputs) that gives every robot the same weights, and a
separate Wait scorer (7 global inputs). Written in NumPy with a hand-written
Adam optimiser.

**How does action masking work?**
Only valid actions are scored, sampled or maximised; the next state's valid
actions are stored in replay so the target also maximises over valid
actions only.

**What loss, and any stabilisation?**
Plain mean squared error, no Huber loss, no clipping, unscaled rewards. A
pilot tried a "stable" bundle (Huber, clipping, reward scaling, slower
target sync, other γ) and it lost on validation.

**How many updates and target syncs?**
One update per tick once replay holds 32 transitions, about 700,000 per run.
A hard copy to the target networks every 100 updates.

**What does Double DQN change?**
Only the target: the online network chooses the next action, and the target
network evaluates it. This reduces overestimation from maximising over
noisy estimates.

**What is the exploration schedule?**
DQN: linear from 1 to 0.05 over 350,000 decisions (half of training).
Tabular: geometric decay with the same endpoints over the same number of
updates.

**Why does tabular Q behave like nearest greedy?**
Unvisited entries read as 0 while visited ones are negative (all rewards
are ≤ 0), so an unvisited action wins, and full ties go to the nearest
robot. On the big maps it never saw such large distances, so 56 of 60
big-map episodes were identical to nearest greedy.

**Why did the neural learners first learn to wait?**
No ablation isolates the cause. A plausible hypothesis: most stored
transitions are forced Waits, the immediate reward ignores the action, and
the targets are large. Say clearly that this is a hypothesis.

**Is checkpoint selection biased?**
Yes. Taking the best of 20 validation points on 10 validation episodes is
optimistic. That is exactly why the validation edge over risk-aware greedy
vanished on held-out seeds.

**How does transfer to the big maps work?**
The same feature code runs on the big maps without retraining. DQN gets
distance inputs far outside its training range, squeezed into a narrow
band by d/(d + 20). Tabular Q falls back to nearest greedy.

**Is there learning during evaluation?**
None. No exploration, no updates; tests check that weights, replay and the
exploration schedule stay unchanged.

**Why γ = 0.95 for tabular and 0.99 for DQN?**
In the pilot, tabular with 0.95 and 0.99 tied, and the tie rule kept the
class default 0.95. For DQN, 0.99 won outright.

**How many decisions actually mattered?**
On the small map, only about 8% (light) and 21–24% (heavy) of ticks offered
a real choice; the rest were forced Waits.

**Why compare with risk-aware greedy, not only nearest greedy?**
The proposal named it the key test: a learned policy must beat the strongest
simple rule. Risk-aware greedy uses the same risk information the learner
gets.

**How would you make RL work better?**
A reward that credits the chosen assignment more directly (for example, a
per-task completion reward or reward shaping), a richer state (belief
features or recurrence), unbounded or map-normalised distance features,
longer training on the target maps, and more seeds. None of this was tested.

### K4. Module 3 questions

**Why BFS distance and not Manhattan distance?**
Shelves make Manhattan distance a weak bound. BFS gives the exact distance
around obstacles, ignoring robots and risk, and it is admissible and
consistent for every step cost used here.

**Where is the "hierarchical" part of WHCA*?**
Silver's reverse-resumable A* is replaced by a full BFS distance map per
goal, recomputed in every call. Nothing is reused between calls.

**Why can the first robot in an order plan through others?**
It sees an empty reservation table; later robots must avoid it. If no
cyclic order works, the call fails, and the robots hold. The execution
resolver still prevents collisions.

**Why do two robots meeting head-on in a corridor cycle under WHCA*?**
With k = 2 and h = 1, the higher-priority robot advances and the other
retreats; next tick the priority flips, and the positions and priority
repeat. CBS plans both robots together and solves those instances.

**Is windowed ECBS complete for one window?**
Without a cap, yes: all robots waiting is always conflict-free and the
window search space is finite. So every windowed-ECBS failure came from the
25-node cap. Rolling execution as a whole is still not complete.

**What does ω = 1.5 guarantee?**
The returned window's objective J_w is at most 1.5 times the optimal J_w
for that window. It says nothing about executed cost, service time or
completion. In E7, ω = 1.1 and 1.2 gave identical decisions.

**How is your ECBS different from Barer et al.?**
Focal selection only at the high level (fewest conflicts, then cost, then
insertion order); the low level is exact A*, not focal search.

**Which conflict does CBS split on?**
The earliest timestep, vertex conflicts before swaps. A swap becomes an
edge constraint on that robot's own move.

**How is SOC defined?**
The sum of the times each robot last enters its goal. This equals CBS's
Σ(path length − 1).

**How can you call a cycle "proven"?**
The replay is deterministic and its stored state contains every input to
the controller. A repeated state means it will repeat forever. It proves a
cycle of this controller, not that the instance is unsolvable.

**Why does a large β break windows but not full trips?**
The terminal distance has no risk, so a risky crossing can always stay just
past the horizon. Proposition 1 needs β(ρ_max − ρ_min) < 1: 0.96 at β = 1,
1.92 at β = 2. Full-trip ECBS must pay for every cell on its route; it
completed 40 of 40 runs.

**Does the wait penalty fix the failure?**
No. It changes only the form: robots stand still with η_W = 0 and shuttle
back and forth with η_W = 1.3.

**How would you fix it?**
Put risk into the terminal cost, for example a risk-weighted distance to
the goal, so postponing a crossing no longer looks free. Or plan full
trips. The paper names a risk-aware terminal cost as the first next step.

**Is risk time-varying inside a window?**
The planning code accepts ρ(v, t), and tests use it, but the experiments
pass a snapshot that ignores time.

**What happens when the planner fails?**
Every robot holds for that tick and the failure is counted. There is no
switch to another planner.

**Why is CA* slowest per call?**
It replans full trips every tick, over a long horizon, and scans every
reserved path for each successor state.

**Why can CA* fail?**
A fixed order with no backtracking; robots parked at goals act as permanent
walls; earlier robots ignore later robots. It failed up to 7 times at k = 6
in E8.

**Why did CBS fail on some 12 × 24 crops?**
The 5,000-node cap, with no symmetry reasoning: 15 of 500 instances.
Full-trip ECBS solved all 15, so they are feasible.

**What does "Int." mean in the E8 table?**
CBS-solved instances whose optimum exceeds the free-flow bound, that is,
instances where robots really must interact: only 4 to 32 per 100. That is
why the mean cost ratios stay near 1.

**Why h = 1?**
So robots react to the newest congestion estimate every tick. In E7, h = 2
or 4 cut planning time by 23–40% and changed cost by at most 3.2%, which
the sign test could not distinguish.

**What do robots already at their goal do?**
CA*: park forever (after dodging earlier paths). WHCA*: stay if no earlier
reservation enters the goal within the window. ECBS: stay at zero cost,
unless a constraint forces them off.

**Is ms/call comparable across planners?**
Only within this Python implementation. It times the whole planning call,
averaged per episode and then over completed episodes.

**Why is windowed ECBS faster than WHCA* here?**
In sparse traffic its root node is usually conflict-free, so it rarely
branches; its low level stops at the first state at the window boundary;
and WHCA* recomputes distance maps for each order attempt and scans all
reserved paths. This is implementation-specific, and it was not profiled.

**Are PBS or the pure WHCA* variant in the results?**
No. They appear only in demos and tests.

**Why is optimal MAPF hard?**
Finding a minimum sum-of-costs or makespan solution is NP-hard (Yu and
LaValle 2013), and the joint state space grows exponentially with the
number of robots. CBS avoids the joint space in practice but still has
exponential worst cases.

### K4b. "Where is it in the code?" questions

| Question | Answer |
|---|---|
| Where is the HMM filter? | `probabilistic/filter.py`, `HMMFilter.update()` (predict, then condition) |
| Where is Baum–Welch? | `probabilistic/baum_welch.py`, `_forward_backward()` and `fit_baum_welch()` |
| Where does the system update beliefs each tick? | `simulation/environment.py`, `step()`, which calls `RiskMap.update()` for every segment |
| Where is cell risk computed? | `integration/risk_map.py`, `RiskMap.risk()` = P(C) + P(B) |
| Where is the reward computed? | `assignment/environment.py`, `step()`: U is counted after assignment, before movement |
| Where are the candidates chosen? | `assignment/environment.py`, `_candidate_paths()` (A*, three nearest idle robots) |
| Where are the DQN targets? | `assignment/dqn.py`, the target computation (Double DQN switch at lines 583–590) |
| Where is rolling WHCA*? | `algorithms/whca_star.py`, `plan_whca_window()` and `_windowed_a_star()` |
| Where is the ECBS focal rule? | `algorithms/ecbs.py`, lines 277–297 |
| Where is the risk-aware step cost? | `algorithms/whca_star.py` lines 316–320; `algorithms/ecbs.py` lines 69–81 |
| Where are conflicts defined? | `algorithms/conflicts.py`, `detect_conflicts()` |
| Where are blocking and delays applied? | `assignment/environment.py`, `_resolve_execution()` (system); `experiments/m3_routing.py`, `resolve_moves()` (E6–E8) |
| Where is the oracle built? | `experiments/runner.py`, around lines 64–80 |
| Where are the sign test and bootstrap? | `experiments/statistics.py`, `paired_summary()` |
| Where is the final-run gate? | `experiments/storage.py` lines 83–105 (similar gates in `m1_study.py` and `m2_train.py`) |
| How are seeds derived? | `simulation/random_seeds.py`, `derive_seed()` |
| Where is the stall monitor? | `simulation/progress.py` |
| Where are the segment rules? | `benchmarks/aisle_segments.py`; archived CSVs in `results/m3_d5_proposal_maps/segment_mappings/` |

**How many tests, and what do they cover?**
413 tests in 36 files: the HMM, filter, Baum–Welch, baselines and metrics;
the risk map, congestion and simulation; task assignment, the DQN and
Double DQN targets; A*, CA*, WHCA*, CBS, ECBS and rolling execution; stall
metrics; the experiment harness; the M1, M2, M3 and system studies; the
paper figures and numbers; and smoke runs.

**Why NumPy and not PyTorch?**
The networks are tiny (10 → 32 → 1), so no GPU is needed. Plain NumPy keeps
the dependencies small and the code fully transparent and reproducible.

**Why Python?**
Readability and team familiarity. The cost is speed, so the paper says the
runtimes describe this Python implementation, not optimized planners.

**How big is the code?**
About 11,800 lines in the package, plus tests, experiment configs and paper
tooling.

**How do I quickly show that it runs?**
`uv run python -m mapf_warehouse.experiments e9 --smoke` runs a
seconds-long version of the full system and writes a fresh result folder.


### K5. System (E9) questions

**If the oracle knows the truth, how can it do worse?**
It knows the current state, not the future. Congestion changes while a
robot travels (free spells last about 5 ticks, blocked about 3; my
calculation). Sharper 0/1 risk can steer assignments and routes toward
choices that age badly. So the oracle is a sensitivity test, not an upper
bound and not an optimal scheduler.

**Blocked entries fell by 28%. Why did throughput not rise?**
Overload. At the higher load, 30.1 tasks arrive per window and four robots
complete only 9.2–10.2. On Map 2 the risk map saved about 188 robot-ticks,
7.8% of the 2,400 measured robot-ticks, which buys at most about 0.7 extra
completions. The confidence interval for throughput includes that size.

**Why choose loads 0.005 and 0.05?**
The lower load is near what four robots can serve (2.3–2.6 of 2.8 arrivals
completed); the higher load is a stress test far beyond capacity. The paper
names loads near capacity as a next step, because that is where saved
robot-ticks could become completions.

**Why warm-up, and why no drain?**
The 100 warm-up ticks let the queue and beliefs leave their start state.
Measuring a fixed 600-tick window with arrivals continuing gives every
condition the same exposure; unfinished tasks are reported as backlog
rather than hidden by draining.

**Robots observe under 1% of segment-ticks. How can the risk map help at
all?**
Reports come from segments within one step of a robot, which are exactly
the segments it is about to enter. So the estimate is accurate where the
next move happens, even though it is near the prior elsewhere.

**Which module's use of risk matters more?**
Routing. In the focused cases, risk only in assignment left 28–42% more
blocked entries than risk in both modules; risk only in routing was within
2–6%.

**Did risk change where robots sense?**
Hardly: sensing coverage was 0.62–0.83% of segment-ticks in every
condition, and risk changed it by at most 0.03 percentage points. The
feedback loop exists in principle, but it was very weak here.

**Were there collisions?**
No committed collisions in any measured tick. Execution rules prevented 21
conflicting moves in total. The stall indicator fired twice in 120
episodes.

**Why does no-risk still differ from "nothing"?**
With zero risk, risk-aware greedy reduces to nearest greedy, and the
planner keeps its non-goal wait penalty η_W = 1.3. Setting risk to zero
does not remove every routing preference.

### K6. Statistics questions

**Why are your p-values 0.0625 in E1 and E5?**
That is the smallest value an exact two-sided sign test can give with five
units: 2 × (1/2)^5. It means all five seeds agree.

**Why a sign test and not a t-test?**
With 5 to 20 units we cannot check normality. The sign test is exact and
assumption-free about the shape of the differences. It ignores magnitudes,
so we report a bootstrap interval for the size.

**Why a percentile bootstrap?**
It is simple and needs no normality assumption. With few units it is
coarse, so the paper calls the intervals descriptive.

**Why not correct for multiple comparisons?**
The tests are exploratory and labelled so. Some "detectable" differences
could be chance. Consistent direction across all seeds and both maps gives
extra support, but we do not claim confirmatory significance.

**Why not treat robot-ticks as samples?**
Ticks in one episode are strongly correlated, so treating them as
independent would make the intervals far too narrow. The independent unit
is the seed or the instance.

**Why pair the comparisons?**
The same seed gives the same task arrivals and congestion under every
condition. Differences then remove seed-to-seed variation, which makes
small effects visible with few seeds. Trace hashes confirm the pairing.

**How do you average the three training repeats?**
Within each task seed first, then do seed-level inference. The training
repeats are not independent test units.

### K7. Process and reproducibility questions

**How do you know you did not tune on the test set?**
Validation seeds selected every setting. Held-out seeds ran once from
committed code; the runner refuses a final run from uncommitted code or
unreserved seeds; no held-out result changed a setting.

**How do you know the negative results are not bugs?**
Several independent checks: the known-parameter filter (the filter code is
right); the CBS optimum (the planners' costs are right); exact replays of
each stuck robot alone (the cycles come from risk costs); trace hashes
(conditions see the same world); 413 automated tests; a fresh-clone
rebuild of every report and figure; and a script that ties every number in
the paper to its source file.

**Can someone reproduce the paper?**
Yes. `scripts/fresh_clone_check.sh` clones a committed revision, installs
the locked environment, runs the tests, Ruff, every smoke run, every report
rebuild, the figures and the number check, and requires byte-identical
outputs (report PDFs may differ only in their timestamp).

**What hardware and how long?**
One laptop (Apple M5, 10 logical CPUs, Python 3.11), within a planned
budget of 12 summed runner-hours including pilots. Metered: M1 21.9 min,
M2 172.5 min, M3 93.7 min, E9 64.6 min.

---

## Part L. How to answer when you are not sure

1. **Restate the question** in one sentence. It buys time and avoids
   answering the wrong question.
2. **Separate measured from plausible.** "We measured X. A plausible
   reason is Y, which we did not isolate."
3. **Say what the study did not test, and how you would test it.** For
   example: "We did not ablate the reward. I would compare the current
   backlog reward with a per-task completion reward on the same seeds."
4. **Point to the evidence.** "That number is in Table 6 of the paper and
   in `results/paper/e9/primary-v1/report/summary.csv`."
5. **Never invent a number.** "I do not have that number in mind; it is in
   the E6 summary file. The direction was..."
6. **Use the limitations as strength.** "That is a stated limitation, and
   here is the next step that would address it."

Useful phrases:
- "Within this bounded study..."
- "Not detectable with ten seeds; the interval is [...]."
- "That is a sufficient condition, not a necessary one."
- "The oracle is a current-state snapshot, not a forecast."
- "The bound holds for the window objective, not for executed cost."

---

## Appendix. Small paper fixes found while writing this guide

These do not change any result. Each was found by comparing the paper text
with the code or the result files. If the team edits the paper, run
`uv run python paper/check_numbers.py` again afterwards.

1. **Table 1, E2 row:** "55 fits × 5 restarts" reads like 275 fits. The
   code runs 55 fits in total: 11 settings (5 noise levels for E1, 6
   length/segment settings for E2) × 5 restarts.
2. **E5 decision replays:** "DQN chose a different robot than nearest
   greedy in ... 15.3% of heavy-load contexts" is 1 − agreement (0.847), so
   it includes the 0.77% of decisions where DQN waited. A different robot
   alone is about 14.5%. The light-load 40.5% is exact (no waits).
   (`results/paper/m2/e5-v1/report/decision_summary.csv`)
3. **M2 method text:** tabular Q's action key also contains the robot ID and
   an uncapped integer distance; unvisited entries (value 0) beat every
   visited entry (all negative), not only in full ties; the tabular
   exploration endpoints (1 to 0.05 over 350,000 updates) are not stated.
4. **Execution rules:** the paper lists vertex contention before swaps; the
   code resolves swaps first. The outcome rules are the same.
5. **Algorithm 2:** says a failure is returned "with its limit/status
   recorded"; `ecbs()` returns a bare None and the caller records "no
   window".
6. **E8 caption:** omits the 20-second limits and the 5,000-node cap on
   full-trip ECBS.
7. **E9 text:** "37 served every task" includes 6 lower-load episodes that
   had no tasks in the window.
8. **Stale status text:** `configs/experiments/protocol.json` ("status") and
   parts of `docs/experiment_harness.md` still say the evaluation has not
   run.
