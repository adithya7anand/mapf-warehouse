# Drop 19 (Claude): final project review, December 15

## What was reviewed

Five reviews ran in parallel, each read-only and independent of the others:

- M1 and E1–E3;
- M2 and E4, E5 and E5b;
- M3 and E6–E8;
- the simulator, integration loop, harness, E9 and reproducibility;
- the paper as a document.

Each review recomputed paper numbers from the committed raw files. I checked
every finding against the code and data before changing anything.

## Result

No finding changes a result, a verdict or a conclusion.

These were recomputed and match:

- the E5b gate: 2 wins, 7 ties and 0 losses, with Holm over the 9 cells;
- every E1–E3, E6–E8 and E9 number and table in the paper;
- the seed splits, which do not overlap;
- the `cf510cc` case-reporting fix;
- ES training, against Algorithm 5;
- CBS optimality and the ECBS bound, checked by brute force on small
  instances;
- Proposition 1, also tested on about 124,000 single-robot cases.

All 474 tests, ruff, the number check and the paper build pass.

## Fixes

### Paper

Each fix is in `paper/main.tex`, with a matching entry in
`paper/check_numbers.py` wherever the text has numbers.

- **E2 setup row.** The setup table said "55 fits × 5 restarts". There are 55
  fits in all, with 5 restarts per setting. The caption now says that E2's
  units are fits on training logs.
- **E2 learning grid.** The 24-segment mean (0.018) leaves out one restart.
  That restart converged to a poor optimum and its states could not be
  ordered. The text now says so and gives its error (0.306).
- **E9 completions.** "2.3–2.6 of 2.8 arrivals were completed" mixed window
  completions with the window's arrivals. The text now gives both counts and
  says that the completions include tasks that arrived during warm-up.
- **E9 lower load.** The Map 2 backlog-area cut (6.7%, p = 0.04) was missing
  next to the blocked-attempt and delay cuts.
- **E9 sensing.** The text said sensing "observed" 0.62–0.83% of
  segment-ticks. Those figures are eligibility rates.
- **Figure 13 caption.** Blocked entries and delays fell at the heavy load and
  on Map 2 at the lower load, not everywhere.
- **v2 learners.** Warm-start episodes act ε-greedily on the prior. Tabular v2
  also fits the visited residuals. Coverage counts visits, warm-start visits
  included. This changes Algorithm 4, the DQN v2 paragraph and Table 22.
- **ES.** Common random numbers share task arrivals and hidden congestion
  states. Movement-delay and sensor draws depend on the decisions, so they are
  not shared.
- **E6 caption.** SOC/LB, ms/call and Blocked all average finished episodes
  only.
- **Guarantees table.** Proposition 1 covers rolling WHCA* and windowed ECBS
  for one robot. It does not cover CA*.
- **E7.** Windowed ECBS now fails "in the same way as" WHCA*, not "exactly
  like" it, because the stuck-robot counts differ slightly.
- **Appendix D.** Table 24 covers the assignment studies only. The text now
  states M1's and M3's seeds.
- **Small fixes.**
  - The Table 5 caption names "Throughput", as the table does.
  - The Huber setting no longer reuses δ.
  - The semi-MDP return no longer reuses k.
  - The notation table is now referenced.

### Docs

- `README.md`: the suite has 474 tests (it said 413).
- `paper/README.md`: Figure 11 reads `m3/heldout-v1/live.csv`, not
  `report/live.csv`.
- `docs/architecture.md` and `docs/module_interfaces.md`: the E9 oracle
  condition (`oracle_system`) also feeds the assignment risk input. Only
  `oracle_planner` is planner-only.
- `docs/experiment_harness.md`: the stale "future final system command" is
  replaced with the E9 command that ran.
- `docs/m2_e5b_experiments.md`: run `check_e5b_reproduction.py` before
  `m2_e5b --report`, because `--report` rewrites the committed report in
  place.
- `docs/m1_experiments.md`: notes the 120 s fit timeout and that results on
  slower machines may differ.
- `docs/whca_failure_analysis.md`: its ablation data and figures were never
  committed, and the doc now says so. The file keeps its Windows line endings.

## Left as is

- `configs/experiments/protocol.json` keeps its dated freeze notes, such as
  "Final evaluation is unrun". They describe the protocol on 2026-11-23.
  Editing a frozen protocol afterwards would be worse.
- The explainer, the viva guide and the A4 sheet still describe M2 before ES.
  They are not graded.
- `pyproject.toml` has listed an author name and a personal email address
  since the first commit. Remove them only if the authors want to.

## Checks after the fixes

- `paper/check_numbers.py` passes: 116 claims and 195 facts.
- Tests, ruff and the paper build pass. The PDF has 32 pages and no overfull
  boxes.
- Some floats moved by one page. I inspected pages 11, 14, 15 and 20–32.
- `scripts/fresh_clone_check.sh` passes all 22 steps on a scratch commit of
  these files.

## Still to do, each with Adithya's OK

All three authors confirmed their statements on December 15: Adithya in chat,
and Soham and Minseong in person. At release:

1. Add the revised assignment study (ES, E5b) to the joint-work sentence.
2. Remove the "[Draft…]" marker.
3. Build with `--final`.
4. Rerun the fresh-clone check with `--final-paper`.
5. Commit and push.
6. Merge PR #3.
7. Tag `v1.0-submission`.
