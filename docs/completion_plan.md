# Submission completion plan: 10 drops

**Deliverable:** AAAI-format paper with a link to this repository, due **Tuesday, 15 December 2026, midnight**. No extensions.
**Repository:** <https://github.com/adithya7anand/mapf-warehouse> (public)
**Starting point:** tag `baseline-pre-drops` (commit `210ac70`)
**Working branch:** `submission-drops`. Merge into `main` at three checkpoints: after Drops 3, 7 and 10.

## Progress

| Drop | Theme | Owner | Target | Status |
|---|---|---|---|---|
| 1 | Repository hygiene | Adithya | Nov 21–22 | done (`drop-01`) |
| 2 | Routing correctness and deadlock metric | Minseong | Nov 23–24 | pending |
| 3 | Shared experiment harness and statistics | all | Nov 25–26 | pending |
| 4 | M1 estimation experiments | Adithya | Nov 27–28 | pending |
| 5 | M2 assignment experiments | Soham | Nov 29–Dec 1 | pending |
| 6 | M3 routing experiments | Minseong | Dec 2–3 | pending |
| 7 | System-level experiment | all | Dec 4–6 | pending |
| 8 | Paper: template, background and methods | all | Dec 7–9 | pending |
| 9 | Paper: experiments, results and conclusion | all | Dec 10–12 | pending |
| 10 | Reproducibility check, polish and release | Adithya | Dec 13–14 | pending |

Dec 15 is kept free as a buffer. Drops 4, 5 and 6 touch separate modules, so the three of you can run them in parallel once Drop 3 lands; that moves Drop 7 earlier.

## Git conventions

- Commit messages start with the drop number: `drop-02: fix CA* goal conflicts`. A drop may have several commits.
- Each drop ends with passing `pytest`, a clean `ruff check .`, an updated row in the progress table above, and an annotated tag `drop-NN`.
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
| M1: about 47% accuracy on proposal maps because sensing covers under 1% of segment-steps | 4 (coverage sweep and analysis) |
| M2: short training; DQN and Double DQN lose to greedy; learning curves never plotted | 5 |
| M3: tiny sweeps of w, h and the ECBS bound; CBS check with 2 agents; WHCA* finds no solution at β = 5 | 6 |
| System: 12 runs, 2 seeds, about 3 tasks per run | 7 |
| Results reproducible only on the original Windows machine | 3, 10 |

## Drops

### Drop 1: Repository hygiene (Nov 21–22)

- Create the `submission-drops` branch.
- Delete the tracked backup and copy files in `examples/` (`* - Copy.py`, `* - backup_1.py`, `*.bak`, `old_*.py`, `*.baseline.py`, `*_v1_backup.py`) and the empty `tests/test_reports.py` and `examples/run_congestion_demo.py`. All of them remain recoverable from `baseline-pre-drops`.
- Remove the shadowed first definition of `_sample_emission` in `simulation/congestion_generator.py`. Python already uses the second one, so behaviour doesn't change.
- Fix the 14 ruff findings. Check each implicit string concatenation for a missing comma, and each late-bound loop variable for a real bug.
- README: remove references to files that don't exist, add macOS/Linux (bash) commands, and link this plan.
- Move the proposal PDF to `docs/proposal.pdf` and fill in the `pyproject.toml` description.
- **Done when:** all tests pass, `ruff check .` is clean, tag `drop-01` exists.

### Drop 2: Routing correctness and deadlock metric (Nov 23–24)

- **CA\* goal conflicts.** A robot planned later must not park on a cell that an earlier robot's reserved path enters after the later robot arrives. Add regression tests built from the failing instances in the `m3_d5` benchmark.
- **Windowed ECBS.** Resolve conflicts only for time steps up to w, as in Rolling-Horizon Collision Resolution (Li et al. 2021), with a focal low-level search bounded by `w_ECBS`. Keep the current full-horizon version under a separate name for comparison.
- **Shared heuristic.** Give CA\*, CBS and ECBS the same true-distance (BFS) heuristic WHCA\* already uses, as the proposal states.
- **Deadlock metric.** Count an episode-level deadlock event when two or more robots with goals make no progress toward them for D consecutive steps (default D = 20). Also count robot-steps spent stuck. Record it in the lifelong execution loop (`assignment/environment.py`). Collisions remain zero because the execution step blocks them; record the blocked attempts instead.
- **Done when:** CA\* returns no colliding solutions on the benchmark instance set; windowed ECBS stays within w_ECBS of CBS cost inside the window on small instances; new tests pass.

### Drop 3: Shared experiment harness and statistics (Nov 25–26)

- Add a `mapf_warehouse.experiments` package with:
  - one config dataclass covering the map, fleet size k, task rate λ, A, B, π, delay probability q, w, h, β, policy, planner and seeds;
  - one `run_episode(config)` that returns every metric the proposal lists: throughput, service time (mean and 95th percentile), planning time per step, movement delays, deadlocks, blocked conflict attempts, observation coverage and step-cap hits.
- Add a command line, `uv run python -m mapf_warehouse.experiments <name> [--smoke]`, that writes to `results/paper/<name>/`.
- Add statistics helpers: paired bootstrap confidence intervals and a sign test across shared seeds, in NumPy so no new dependency is needed.
- Add plotting helpers with one figure style shared by the whole paper.
- Add a smoke test for every experiment (`--smoke` finishes in under 30 s) and allow `results/paper/` in `.gitignore`.
- **Done when:** the step-7 end-to-end comparison reruns through the harness and reproduces its earlier numbers for the same seeds.

### Drop 4: M1 estimation experiments (Nov 27–28), owner Adithya

- **E1, estimator comparison.** Compare four estimators: the filter with true parameters, the filter with Baum–Welch parameters, the last reading, and the stationary distribution. Run 5 noise levels × 4 missing rates × 30 seeds and report accuracy, multiclass log-loss, Brier score and calibration (expected calibration error and a reliability diagram). This tests the hypothesis "filtering beats the baselines by more as readings get sparser and noisier".
- **E2, Baum–Welch learning.** Measure parameter error against log length and number of pooled segments, the convergence rate across restarts, and check that the emission-based state ordering handles label switching.
- **E3, sensing coverage on the proposal maps.** Sweep fleet size and report radius, and plot accuracy against the fraction of segment-steps observed. This explains the under-1% coverage and the feedback loop the proposal predicted.
- **Coupled HMM:** dropped as a stretch goal. The paper says so, and Drop 10 picks it up only if time remains.
- **Figures:** each metric against missing rate per estimator; reliability diagram; Baum–Welch error against data size; accuracy against coverage.

### Drop 5: M2 assignment experiments (Nov 29–Dec 1), owner Soham

- **Training.** Train longer (target 1,000–2,000 episodes), confirm inputs are normalised, use a Huber loss or gradient clipping, and run 5 seeds. Evaluate with exploration turned off (ε = 0); the audit suggested ε may keep decaying during evaluation.
- **E4, learning curves.** Plot tabular Q-learning, DQN and Double DQN on the small map: mean return with confidence bands over 5 seeds.
- **E5, policy comparison.** Compare DQN and Double DQN with nearest-robot greedy and risk-aware greedy across three task rates λ, k ∈ {4, 8} and two congestion levels, on the small map and proposal map 1, with 10 seeds.
- **Analysis.** Show which decisions differ between DQN and greedy, and when each wins. A negative result is acceptable if the paper explains it.

### Drop 6: M3 routing experiments (Dec 2–3), owner Minseong

- **E6, scaling.** Compare CA\*, WHCA\* and windowed ECBS for k ∈ {4, 8, 12, 16, 20} on both maps, using all 25 scenario files. Report success rate, sum of costs, runtime and deadlocks.
- **E7, parameter sweeps.** Sweep w ∈ {4, 8, 16}, h ∈ {1, 2, 4}, w_ECBS ∈ {1.1, 1.2, 1.5} and β ∈ {0, 1, 2, 5}. Find out why rolling WHCA\* returns no solution at β = 5.
- **E8, optimality check.** Compute the suboptimality ratio against CBS for k = 2 to 6 over many small instances.
- **Figures:** success and runtime against k; sweep heatmaps; suboptimality distribution.

### Drop 7: System-level experiment (Dec 4–6)

- **E9, main comparison.** Compare no risk map, the HMM risk map and the true congestion state (oracle) on both maps:
  - 20 shared seeds;
  - task arrivals over at least 200 steps, with λ high enough to load the system without letting the backlog grow unboundedly;
  - risk-aware greedy assignment with rolling WHCA\* routing.
- **Secondary factors** on fewer seeds: planner (WHCA\* vs. windowed ECBS) and policy (greedy vs. DQN).
- **Analysis.** Report every system metric with paired confidence intervals. Measure the cost of uncertainty as the gap between oracle and HMM performance. Explain any case where the oracle does worse.
- **Output:** the paper's main figure and results table.

### Drop 8: Paper template, background and methods (Dec 7–9)

- Add a `paper/` folder with the AAAI-27 author kit (<https://aaai.org/authorkit27/>), `main.tex`, `references.bib` seeded from the proposal, and a `latexmk` build. Downloading the kit needs your OK; alternatively, add it yourself.
- Write the abstract (draft), introduction, background (HMM filtering, MDPs and Q-learning, MAPF and CBS) and related work.
- Write the project description: the formal problem, each module's algorithm with equations and pseudocode written by its owner, and the integration loop.
- Put the code link to the repository in the paper.

### Drop 9: Paper experiments, results and conclusion (Dec 10–12)

- Write the experimental setup tables and include the figures from Drops 4–7.
- Discuss where each method succeeds and fails, including the DQN result and the sparse-sensing result.
- Write the conclusion, limitations, what each member learned and each member's contribution.
- Compile a full draft and check the page count.

### Drop 10: Reproducibility check, polish and release (Dec 13–14)

- From a fresh clone: run `uv sync`, `pytest`, every experiment's smoke run, and regenerate all paper figures from `results/paper/`.
- Add a script that checks every number quoted in the paper against the CSV files.
- Final README: a table mapping each figure and table to the command that produces it.
- Proofread, build the final PDF, tag `v1.0-submission`, merge to `main` and push.
- Submit the PDF on Canvas.

## If the schedule slips

Drops 1, 2, 3, 7, 8, 9 and 10 must happen. Shrink Drops 4–6 before cutting anything else:

1. fewer seeds in E1 and E5;
2. a smaller sweep grid in E7;
3. drop the secondary factors in E9.

Each team member's module still needs one experiment with figures; the course requires each person to analyse their own algorithm.
