# Submission completion plan: 10 drops

**Deliverable:** AAAI-format paper with a link to this repository, due **Tuesday, 15 December 2026, midnight**. No extensions.
**Repository:** <https://github.com/adithya7anand/mapf-warehouse> (public)
**Starting point:** tag `baseline-pre-drops` (commit `210ac70`)
**Working branch:** `submission-drops`. Merge into `main` at three checkpoints: after Drops 3, 7 and 10.

**Drop 1 planning supplement (2026-11-21):** repository hygiene is already
committed at `3a1da4e` / `drop-01`. The scope/evidence planning supplement is committed at `9d17b56`. See the
[acceptance record](drop01_acceptance.md),
[proposal traceability matrix](proposal_traceability.md),
[experiment budget](experiment_budget.md), and [paper outline](../paper/outline.md).
The budget document governs core versus optional experiment sizes below; broad
sweeps are targets, not an obligation to exceed the bounded compute budget.

## Progress

### Current checklist — December 1, 2026

The bounded programming and research scope is complete. All three modules,
the shared simulator and E1–E9 are implemented and evaluated. Negative results,
sparse sensing, high-risk-weight cycling and capped searches are reported
limitations, not unfinished features. Coupled HMMs, real robots/sensors and
larger experiments remain future work.

Fresh checks on this checkout passed: 413 tests, repository-wide Ruff, all
eight CLI smoke runs, the paper number check and the 12-page PDF build.
The installed `mapf-warehouse` command now delegates to the real experiment
CLI instead of printing the scaffold greeting. A new
`examples/run_presentation_demo.py` runs the shared simulator and exports its
trace, PNG and self-contained HTML replay. Its default 60-tick scenario gives
16 generated / 12 completed / 4 unfinished tasks and zero committed collisions.
Repeated state/event traces match, and its execution counters agree with the
official episode runner. The snapshot was visually checked. Browser automation
could not open local HTML under its URL policy; actual browser playback and
projector rehearsal remain the team's final demo checks.

Remaining work, in presentation order:

1. **Demo rehearsal:** run the [integrated demo](presentation_demo.md) on the
   presenting laptop, practice the explanation and keep its offline replay and
   trace available. A short teaching run demonstrates the mechanism; E1–E9
   remain the performance evidence.
2. **Understanding:** each person studies their module and the shared loop,
   then uses the [viva guide](viva/README.md) for a team mock Q&A.
3. **Oral presentation:** adapt the poster material into a shareable oral deck,
   export it locally, assign speakers and rehearse. The professor's stated
   slot is 10 minutes plus 10 minutes of Q&A; the requested detailed rehearsal
   version is 15 minutes (about five each). The [speaking plan](presentation_plan.md)
   includes both cuts. Observe the other teams on Thursday, December 3, and
   present on Monday, December 7 (dates supplied by the user).
4. **Paper sign-off:** each author confirms their actual contribution; then
   remove the draft marker, finalize the date/release reference and build
   status, and proofread the final PDF.
5. **Release and submission:** include the local preparation changes, reconcile
   branches, create the final tag, publish the reviewed revision and verify
   it from a fresh clone; submit the PDF and code link on Canvas by December
   15, midnight. The exact release still awaits the author statements and
   the approval recorded below.

Git state checked locally on November 30: `main` and `submission-drops` both
point to `7d4a94e`; cached `origin/main` has the later README acknowledgement
commit `c03d12a`. The local README preserves that acknowledgement alongside
the viva/preparation additions. No fresh remote query was made and no
`v1.0-submission` tag exists. Consequently the older statements below that
nothing was merged or pushed describe those earlier milestones, not current
repository state. The existing viva guide and these final adjustments still
need a reviewed commit; no commit, merge, tag or push is performed by this audit.

### Milestone history

| Drop | Theme | Owner | Target | Status |
|---|---|---|---|---|
| 1 | Repository hygiene and scope/evidence freeze | Adithya | Nov 21–22 | hygiene done (`drop-01`); planning supplement committed (`9d17b56`) |
| 2 | Routing correctness and stall metric | Minseong | Nov 23–24 | implemented and verified Nov 22; locally committed (`5f03c62`) |
| 3 | Shared experiment harness and statistics | all | Nov 25–26 | implemented and verified Nov 23; locally committed (`bb4e073`) |
| 4 | M1 estimation experiments | Adithya | Nov 27–28 | completed Nov 23: five-seed held-out core, 245/245 jobs; source `1409f35`, results in follow-up commit |
| 5 | M2 assignment experiments | Soham | Nov 29–Dec 1 | core complete Nov 24: nine training runs, 330/330 held-out cases, 90/90 replays; source `fd1f18c`, models/grid `0975472`, results in closing commit |
| 6 | M3 routing experiments | Minseong | Dec 2–3 | core complete Nov 25: 550/550 held-out jobs (543 complete, 7 capped) from source `2e2f82c`; results in closing commit |
| 7 | System-level experiment | all | Dec 4–6 | core complete Nov 25: 120/120 primary and 36/36 focused held-out cases from source `ed5b3bf`; results in closing commit |
| 8 | Paper: template, background and methods | all | Dec 7–9 | template, hashed AAAI-27 kit, build script and methods draft (Nov 25); committed as `2b3c5bc` |
| 9 | Paper: experiments, results and conclusion | all | Dec 10–12 | full draft Nov 25: 12 pages, all study results, 5 figures, 7 tables; clean build; 408 tests; author statements await confirmation |
| 10 | Reproducibility check, polish and release | Adithya | Dec 13–14 | release checks complete Nov 25: fresh clone, number check, README map, 413 tests; author statements, tag/merge/push and Canvas submission remain |
| 11 | Poster session deck | all | Nov 25 | 12-slide 4:3 deck in `poster/`; every number traced to the paper; printing and the session remain |
| 14 | M2 RL fix and measured diagnosis | Claude (M2 owner: Soham) | Dec 12–13 | v2 learners on a residual risk-aware greedy prior: semi-MDP tabular/DQN/Double DQN and an evolution-strategies (ES) residual over the Wait weights; prior-only control equals greedy (tests; 30/30 pilot ties); fresh post-hoc seed splits; greedy capacity pilot (near-capacity 0.2 small map, 0.01 both warehouse maps); diagnostics replay 330/330 frozen E5 cases; headroom and target-noise diagnostic; validation pilot on seeds 41010–41019, ES minus risk-aware greedy: +9.0 at 0.08, +382.0 (95% CI +163.1 to +654.0) at 0.2, +494.9 (CI −100.1 to +1225.9) at 0.22; TD v2 learners not reliably better, tabular v2 far worse; 447 tests; v1 learners and results unchanged |

Dec 15 is kept free as a buffer. Drops 4, 5 and 6 touch separate modules, so the three of you can run them in parallel once Drop 3 lands; that moves Drop 7 earlier.

## Git conventions

- Commit messages start with the drop number: `drop-02: fix CA* goal conflicts`. A drop may have several commits.
- Code drops end with appropriate tests, a clean `ruff check .`, and an updated progress row. Documentation-only supplements use link/diff checks; full regression is required again when code changes or at release. Annotated tags mark accepted milestones and are never moved to hide follow-up changes.
- Present the reviewed diff/checks and ask before staging or making local commits. On Nov 23 the user approved local commits for the reviewed Drops 1–4 changes and the frozen M1 held-out study. On Nov 24 the user approved Drop 5 source, checkpoint/config and results commits plus the full frozen study, and later the Drop 6 source/config and results commits plus its held-out run. On Nov 25 the user approved the Drop 7 source/config commit, both held-out E9 runs and the Drop 7 results commit, and then separate local commits for Drop 8 and Drop 9 and a local Drop 10 commit; the release waits for the authors' contribution statements. Later on Nov 25 the user approved a local Drop 11 commit for the poster deck. These approvals do not include merging, tagging, or pushing. The existing `drop-01` tag remains the hygiene checkpoint.
- Final paper results live under `results/paper/<experiment>/`, which is version-controlled. Each run writes CSV files, a `config.json` with its seeds and parameters, and the git commit it ran from.
- Experiment runs saved anywhere else under `results/` stay local unless `.gitignore` names them.

## How the gaps map to drops

| Gap found in the evaluation | Drop |
|---|---|
| No AAAI paper | 8, 9 |
| No figures from final experiments | 3 (plotting helpers), 4–7 (figures) |
| Leftover backups, empty files, stale README, 14 ruff findings | 1 |
| CA* baseline returns colliding paths in 2–4 of 20 instances | 2 |
| "Windowed ECBS" plans to the goal and then truncates | 2 |
| No deadlock metric, although two hypotheses depend on it | 2, 3 |
| M1: baselines not compared across the noise × missing grid | 4 |
| M1: about 47% accuracy in the sparse patrol fixture (3.25–3.90% eligible); under 1% eligibility in the separate Step 7 task-driven runs | 4 (matched baselines, coverage sweep and analysis; causality not established) |
| M2: short training; DQN and Double DQN lose to greedy; learning curves never plotted | 5 |
| M3: tiny sweeps of w, h and the ECBS bound; CBS check with 2 agents; WHCA* finds no solution at β = 5 | 6 |
| System: 12 runs, 2 seeds, about 3 tasks per run | 7 |
| Historical Windows paths and no verified fresh-clone reproduction of final experiments | 3, 10 |

## Drops

### Drop 1: Repository hygiene and scope/evidence freeze (Nov 21–22)

- Create the `submission-drops` branch.
- Delete the tracked backup and copy files in `examples/` (`* - Copy.py`, `* - backup_1.py`, `*.bak`, `old_*.py`, `*.baseline.py`, `*_v1_backup.py`) and the empty `tests/test_reports.py` and `examples/run_congestion_demo.py`. All of them remain recoverable from `baseline-pre-drops`.
- Remove the shadowed first definition of `_sample_emission` in `simulation/congestion_generator.py`. Python already uses the second one, so behaviour doesn't change.
- Fix the 14 ruff findings. Check each implicit string concatenation for a missing comma, and each late-bound loop variable for a real bug.
- README: remove references to files that don't exist, add macOS/Linux (bash) commands, and link this plan.
- Move the proposal PDF to `docs/proposal.pdf` and fill in the `pyproject.toml` description.
- Add a requirement-to-evidence matrix, bounded experiment plan, and early paper outline; mark untested claims and scope reductions explicitly.
- **Hygiene gate:** all tests pass, `ruff check .` is clean, tag `drop-01` exists (already satisfied).
- **Planning supplement gate:** every proposal commitment has an owner, evidence or a gap, and a planned action; budget and claim boundaries are recorded; the paper outline is linked. Ask the user before its local commit.

### Drop 2: Routing correctness and stall metric (Nov 23–24)

**Verified early on Nov 22:** see the [Drop 2 acceptance record](drop02_acceptance.md)
for the finite-window objective, stall definition and evidence. All 110 historical
CA* cases now return valid solutions; 108 exhaustive small-grid comparisons pass;
the full suite passes 295 tests. Final-paper performance experiments remain in
Drop 6. The reviewed changes are committed locally; no merge or push has run.

- **CA\* goal conflicts.** A robot planned later must not park on a cell that an earlier robot's reserved path enters after the later robot arrives. Add regression tests built from the failing instances in the `m3_d5` benchmark.
- **Windowed ECBS.** Audit the current full-trip-then-truncate behavior. Define the window objective and implement or explicitly scope the intended bounded-horizon variant; document whether low-level search is exact or focal. Keep the current full-horizon variant identifiable. Do not assume truncating a full-trip solution proves a window-level bound.
- **Shared heuristic.** Give CA\*, CBS and ECBS the same true-distance (BFS) heuristic WHCA\* already uses, as the proposal states.
- **Stall metric.** Define a configurable no-progress indicator (initial D = 20 steps), record episode events and robot-steps, and distinguish it from proven deadlock, planner failure, and a time cap. Progress definitions must account for valid temporary detours. Check committed vertex/edge-swap collisions separately from blocked conflict attempts rather than assuming zero.
- **Done when:** CA\* returns no colliding solutions on the benchmark instance set and new tests pass. For a new windowed variant, check its documented objective/bound against exact small-instance references (empirical tests are not a general proof). If retaining only full-horizon ECBS with truncated execution, explicitly record that scope reduction and leave the proposal's windowed-ECBS requirement partial; do not claim a window-level guarantee.

### Drop 3: Shared experiment harness and statistics (Nov 25–26)

**Verified early on Nov 23:** the [harness guide](experiment_harness.md) and
[acceptance record](drop03_acceptance.md) describe the implemented interfaces,
326 passing tests, four smoke profiles, 24 validation pilot cases, and the
prepared 120-case system grid. Pilots support a 100-step warm-up and 600-step
measurement window at lower/higher loads of 0.005/0.05 tasks per tick. These
settings do not prove stability or statistical power; final evaluation is
unrun and requires committed source/configs. Module-specific E1–E8 experiments
remain in Drops 4–6. The reviewed changes are committed locally; no merge or push has run.

- Add a `mapf_warehouse.experiments` package with:
  - one config dataclass covering the map, fleet size k, task rate λ, A, B, π, delay probability q, w, h, β, policy, planner and seeds;
  - one `run_episode(config)` that returns throughput, service time (mean and 95th percentile), planning time per step, movement delays, operational stalls, committed collisions, blocked conflict attempts, observation coverage and step-cap hits. Address the proposal's deadlock question using the explicitly defined stall diagnostic and its limitations.
- Add a command line, `uv run python -m mapf_warehouse.experiments <name> [--smoke]`, that writes to `results/paper/<name>/`.
- Add statistics helpers: paired bootstrap confidence intervals and a sign test across shared seeds, in NumPy so no new dependency is needed.
- Add plotting helpers with one figure style shared by the whole paper.
- Add a smoke test for every experiment (`--smoke` finishes in under 30 s) and allow `results/paper/` in `.gitignore`.
- **Done when:** controlled fixtures reproduce deterministic counts under unchanged semantics; any differences from historical Step 7 due to routing fixes are explained. Do not require identical wall-clock runtimes. Freeze final configs and seed splits after a timing pilot within [the budget](experiment_budget.md).

### Drop 4: M1 estimation experiments (Nov 27–28), owner Adithya

The [methods](m1_experiments.md), [frozen configuration](../configs/experiments/m1_study.json)
and [acceptance record](drop04_acceptance.md) define the bounded study. The
five-seed core and one 80-to-300-iteration refinement were selected using
validation only. The user approved local commits and held-out execution on Nov 23. All 245 jobs
completed from source `1409f35`, with nine figures and explicit negative
results. Total M1 runner time was 21.9 minutes of the two-hour budget.

- **E1, estimator comparison.** Compare four estimators: the filter with true parameters, the filter with Baum–Welch parameters, the last reading, and the stationary distribution. The frozen core is 5 noise levels × 4 missing rates × 5 held-out seeds; the earlier 30-seed target is deferred. Report accuracy, multiclass log-loss, Brier score and calibration (expected calibration error and a reliability diagram). Evaluate whether filtering's advantage changes with sparsity and noise without assuming that it improves monotonically.
- **E2, Baum–Welch learning.** Measure parameter error against log length and number of pooled segments, the convergence rate across restarts, and check that the emission-based state ordering handles label switching.
- **E3, sensing coverage on the proposal maps.** Sweep fleets 4/8/16 and report radii 0/1/2 on both maps, and plot accuracy against eligible segment-ticks. Independent patrols isolate sensing coverage; they do not establish the task-driven feedback loop or explain under-1% coverage causally. Those questions remain in Drop 7.
- **Coupled HMM:** excluded from this submission as a stretch goal. Do not add new algorithms during the release buffer.
- **Figures:** each metric against missing rate per estimator; reliability diagram; Baum–Welch error against data size; accuracy against coverage.

### Drop 5: M2 assignment experiments (Nov 29–Dec 1), owner Soham

The [methods](m2_experiments.md), [frozen configuration](../configs/experiments/m2_study.json)
and [acceptance record](drop05_acceptance.md) record 366 passing tests and the
completed capacity/learner pilots. The selected settings retain original DQN
and Double-DQN defaults and tabular γ=.95. All nine final runs completed 1,000
episodes from source `fd1f18c`; selected models and the 330-case grid were
committed in `0975472` before held-out execution. All 330 cases and 90 decision
replays completed, with seven final figures and no incomplete seed groups.
The learned-policy heavy-load superiority hypothesis is unsupported. Metered
pilot, training and evaluation runtime was 172.5 minutes of the four-hour
allocation. On Nov 24 the user approved the local commits and complete study;
nothing was merged, tagged or pushed. Wider fleet/congestion sweeps and
proposal-map fine-tuning remain outside this completed bounded core.

- **Training.** Train/fine-tune in the actual shared simulator, starting on the small map. Begin with three training seeds under the fixed wall budget; expand toward five seeds and 1,000–2,000 episodes only if the pilot permits. Verify normalization and exploration-disabled evaluation; diagnose instability before choosing a loss/clipping change. Do not assume evaluation mutates epsilon without checking the implementation.
- **E4, learning curves.** Plot tabular Q-learning, DQN and Double DQN on the small map: mean return with uncertainty bands across the actual frozen training-seed count (core three; optional five).
- **E5, policy comparison.** Compare tabular Q, DQN and Double DQN with both greedy baselines on the small map and evaluate transfer on both proposal maps. The core uses at least five held-out task seeds and light/heavy conditions; the three-rate, k ∈ {4, 8}, two-congestion-level, ten-seed grid is an optional expansion within budget. Report all training seeds, not just the luckiest checkpoint.
- **Analysis.** Show which decisions differ between DQN and greedy, and when each wins. A negative result is acceptable if the paper explains it.

### Drop 6: M3 routing experiments (Dec 2–3), owner Minseong

The [methods](m3_experiments.md), [frozen configuration](../configs/experiments/m3_study.json)
and [acceptance record](drop06_acceptance.md) define a bounded study.
E6 executes one-shot instances under live congestion (k ∈ {4, 8}, both maps,
10 instances, no/HMM/oracle risk). E7 varies one factor at a time and
replicates the historical high-`beta` failure on static risk. E8 compares
planners with CBS on 500 small-window instances. 396 tests pass. All 550
held-out jobs ran from source `2e2f82c` (543 complete, 7 capped; 93.7 metered
minutes including two pilots). Planner choice changed runtime more than path
cost. `beta = 0.3` with live M1 risk cut the sum of costs by 6–8%; `beta ≥ 2`
raised it sharply. The high-`beta` failure is explained: the finite window
has no risk in its terminal cost, so a robot can postpone a risky crossing
without limit. A lone robot with fixed risk always arrives when
`beta * (rho_max - rho_min) < 1`. Windowed ECBS fails the same way;
full-trip ECBS does not. On dense small windows, rolling planners can cycle
even without risk. k ≥ 12 stayed outside the budgeted core. On Nov 24 the
user approved the local commits and held-out run; nothing is merged, tagged
or pushed.

- **E6, scaling.** Compare CA\*, WHCA\* and the documented ECBS variant on both maps. Core fleets are 4 and 8 with selected scenarios; expansion toward k ∈ {4, 8, 12, 16, 20} and all 25 scenario files is subject to budget. Report success rate, sum of costs, runtime, and defined stall diagnostics; do not call timeouts or finite stalls proven deadlocks.
- **E7, parameter sweeps.** Sweep w ∈ {4, 8, 16}, h ∈ {1, 2, 4}, w_ECBS ∈ {1.1, 1.2, 1.5} and β ∈ {0, 1, 2, 5}. Find out why rolling WHCA\* returns no solution at β = 5.
- **E8, optimality check.** Compute the suboptimality ratio against CBS for k = 2 to 6 over many small instances.
- **Figures:** success and runtime against k; sweep heatmaps; suboptimality distribution.

### Drop 7: System-level experiment (Dec 4–6)

The [E9 methods](system_experiments.md) and [acceptance record](drop07_acceptance.md)
track the system CLI, archive-safe all-metric paired reports, trajectory
matching audit and focused heavy-load ablations. All 120 primary and 36
focused held-out cases ran from source `ed5b3bf` (64.6 metered minutes
including pilots), with verified task/congestion matching and no collisions.
The HMM risk map cut blocked entries by 14–28% and delays by 7–11% under
heavy load but did not raise throughput detectably; the current-state oracle
did not dominate the estimate. Routing risk, not assignment risk, removed
blocked entries. On Nov 25 the user approved the source/config commit, both
held-out runs and the results commit; nothing is merged, tagged or pushed.

- **E9, main comparison.** Compare no risk map, the HMM risk map and the true congestion state (oracle) on both maps:
  - core target: 10 shared seeds x 2 maps x 2 loads x 3 conditions = 120 episodes; expand to 20 seeds only within budget;
  - pilot-calibrated light/heavy loads, common measurement horizons, and a target of at least 200 arrival steps; report backlog growth when heavy load exceeds capacity;
  - risk-aware greedy assignment with rolling WHCA\* routing.
- The main oracle is a planned evaluation-only current-state input to assignment and routing, isolated from ordinary training/replay. Existing `oracle_planner` informs routing only and remains a separately labelled diagnostic. Implement and verify the extension before claiming the full comparison.
- **Secondary factors** on fewer seeds: planner (WHCA\* vs. windowed ECBS) and policy (greedy vs. DQN).
- **Analysis.** Report every system metric with paired seed-level confidence intervals, failures, and censoring. Treat oracle/HMM differences as information-sensitivity comparisons: current-state oracle heuristics are not optimal schedulers or guaranteed upper bounds. Explain any case where the oracle does worse.
- **Output:** the paper's main figure and results table.

### Drop 8: Paper template, background and methods (Dec 7–9)

The template, bibliography, build script and methods draft were prepared
before Drop 9 and were still uncommitted when it began; their exact bytes
form the `drop-08` commit. The official AAAI-27 files match the SHA-256
hashes in `paper/vendor/provenance.json`. The online reference check named
in the build notes left no saved output, so it is not claimed.

- Expand the Drop 1 `paper/` outline into the official AAAI-27 template (<https://aaai.org/authorkit27/>), `main.tex`, verified `references.bib`, and a reproducible build. Downloading the official author kit is part of the planned work; request tool-level approval only if the environment requires it.
- Write the abstract (draft), introduction, background (HMM filtering, MDPs and Q-learning, MAPF and CBS) and related work.
- Write the project description: the formal problem, each module's algorithm with equations and pseudocode written by its owner, and the integration loop.
- Put the code link to the repository in the paper.

### Drop 9: Paper experiments, results and conclusion (Dec 10–12)

The [Drop 9 record](drop09_acceptance.md) documents the full draft: a setup
table for all nine studies, results for E1–E9 with five figures and seven
tables, a proved arrival bound that explains the high-`beta` failure, a
hypothesis table, discussion, limitations and conclusion. None of the four
proposal hypotheses holds as stated. `paper/figures.py` redraws the figures
from frozen CSVs, and the build records every figure's hash. The paper is
12 pages; the course sets no limit. Each author must still confirm their
contribution statement.

- Write the experimental setup tables and include the figures from Drops 4–7.
- Discuss where each method succeeds and fails, including the DQN result and the sparse-sensing result.
- Write the conclusion, limitations, what each member learned and each member's contribution.
- Compile a full draft and check the page count.

### Drop 10: Reproducibility check, polish and release (Dec 13–14)

The [Drop 10 record](drop10_acceptance.md) documents the release checks.
`scripts/fresh_clone_check.sh` reproduces the tests, all eight smoke runs,
byte-identical report and figure rebuilds, the number check and the paper
build from a fresh clone; its first run exposed a build-pass bug, now fixed.
`paper/check_numbers.py` ties every number in the paper to its source and
found two errors, now fixed. The README maps each figure and table to its
command. Still open: author statements, the final PDF edits, the tag, merge
and push (each needs approval) and the Canvas submission.

- From a fresh clone: run `uv sync`, `pytest`, every experiment's smoke run, and regenerate all paper figures from `results/paper/`.
- Add a script that checks every number quoted in the paper against the CSV files.
- Final README: a table mapping each figure and table to the command that produces it.
- Proofread, build the final PDF, tag `v1.0-submission`, merge to `main` and push.
- Submit the PDF on Canvas.

### Drop 11: Poster session (Nov 25)

The course asks each team for a poster of 12 printed slides in a 4 × 3 grid.
The [poster record](../poster/README.md) gives the deck files, the print
steps, the source of each number and the checks. The poster adds no new
results.

- Show the problem, the algorithms, the baselines, the results with analysis and the plan to finish.
- Trace every number on the slides and in the speaker notes to the paper.
- Print the slides and tape them up for the session.

## If the schedule slips

Drops 1, 2, 3, 7, 8, 9 and 10 must happen. Shrink Drops 4–6 before cutting anything else:

1. fewer seeds in E1 and E5;
2. a smaller sweep grid in E7;
3. drop the secondary factors in E9.

Each team member's module still needs one experiment with figures; the course requires each person to analyse their own algorithm.
