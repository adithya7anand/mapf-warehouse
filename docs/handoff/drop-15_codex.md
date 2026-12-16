# Drop 15 — completed final training and E5b

Codex completed the remaining training, evaluation and audit after Adithya
requested that all remaining work be finished and reviewed. The revised
learners and experiment implementation originated in Claude's Drops 14–15;
the runs used an isolated `codex/final-runs` worktree to preserve clean source.

| Evidence | Commit |
|---|---|
| Final training/evaluation implementation and protocol | `cc4fd47` |
| Twelve completed training runs, selected models and 2,870-case grid | `69e6353` |
| Reviewed case-ID, failure-accounting and worker-recovery fixes | `cf510cc` |
| Completed held-out evidence and report | `c624297` |

Training used `cc4fd47`; evaluation used `69e6353`. Both record
`source_dirty=false`. The corrected report used `b15d89a`, which merges the
review fixes without changing any simulation result. Numeric-looking case
IDs had caused three false missing-case reports; the corrected report has
zero failures. A regression test covers leading-zero and exponent-like IDs.

All four learners completed three runs. TD runs used 1,000 episodes; ES runs
used 500 antithetic pairs, the same 1,000 simulations. All had 20 validation
checkpoints. ES won validation selection (mean −1699.75), ahead of Double
DQN v2 (−1873.25), without using held-out results.

All 2,870 cases completed their measurement window: 433 ended drained and
2,437 had unfinished work at the horizon. There were no timeout/error cases
and no decision-recorder mismatches. Thirty-two policy/seed groups have
undefined completed-task service time, because at least one member finished
no task; these are disclosed and receive no service-time inference. All
primary backlog groups are complete. Prior only matches risk-aware greedy
on all 150 paired control episodes.

The prespecified gate gives **2 wins, 0 losses, 7 ties**. ES lowers small-map
backlog by 393.7 task-ticks at load 0.2 (95% CI −541.3 to −255.7) and 501.3 at
0.22 (−812.2 to −240.7), passing Holm-adjusted sign tests. It does not meet
the five-of-nine “most cases” target; no warehouse cell wins. Gains over the
busy-robot Wait rule are descriptive, and the corresponding sign tests do
not detect consistent seed-level superiority.

Validation:

- 472 tests passed for the reviewed experiment/recovery implementation.
- The independent audit verifies 952 source/input hashes against recorded
  Git objects and recomputes all 484 complete comparisons and the Holm gate.
- All 12 report CSV/JSON files reproduce from just the committed manifest,
  episode CSV and decision CSV; ignored case journals are unnecessary.
- No held-out result changed a checkpoint, hyperparameter, load or test rule.

The [experiment record](../m2_e5b_experiments.md) gives the selection rule,
case grid, statistical interpretation and reproduction commands. All final
figures, conclusions and release checks belong to [Drop 18](drop-18_codex.md).
