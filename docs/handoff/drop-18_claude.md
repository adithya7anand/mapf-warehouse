# Drop 18 — review, E5b results and final paper handoff

- This preserves Claude's methods/citation review. Codex committed that
  existing review as `6c909ab` and completed the remaining results and release
  checks after Adithya instructed it to finish and review all remaining work.
- Branch: `codex/paper-drops`, worktree `tmp/codex-paper-drops`.
- The audited E5b evidence was integrated in `00d083c` from `codex/final-runs`.
- Claude's review below covered paper methods, citations and readability.
  Final evaluation, numerical audit, paper integration and release status are
  recorded separately in [Codex's completion handoff](drop-18_codex.md).

## Review of drops 16 and 17

### Citations

All 13 references that drop 16 added were checked against Crossref,
OpenAlex, PMLR, the IJCAI proceedings, the papers' own PDFs and author pages
(DBLP, the AAAI site, IEEE Xplore and IET refused automated fetches). Authors,
title, venue, volume, number, year and pages match for all 13, and every
sentence that cites one is supported by it. The optional issue numbers of the
AAAI entries were left out, as in the other AAAI entries; their DOIs encode
them.

### Methods against the code

Six statements did not match the code. All six were confirmed in the code and
fixed:

1. WHCA* puts the goal first: it returns the cheapest window that reaches and
   holds the goal, otherwise it minimizes cost plus the boundary distance, and
   it charges goal waits before acceptance. A small reproduction with
   η_W = 0 gave WHCA* J_w = 12 against 10 for windowed ECBS. Fixed in the
   risk-map section, the WHCA* card and the guarantees table.
2. The simulator draws each segment's first state from π, while the filter
   predicts before it conditions, so its first prior is πA. Fixed in Section 5
   and Appendix A; the warm-up covers the offset.
3. E1's offline scoring conditions π directly at the first tick. Fixed in the
   filter card.
4. Conflict order: swaps are rejected, contested cells go to the lowest robot
   ID, then moves into stationary robots are rejected. Fixed in Section 5.
5. A Baum–Welch fit stopped by the wall-clock limit is a timeout and never
   eligible. Fixed in the Baum–Welch box.
6. CBS and windowed ECBS return the same failure at the node cap and on an
   empty OPEN list. Fixed in both boxes.

### Read-through (25 points)

Fixed: abbreviations (RL, FIFO, CI, OPEN, TD, ReLU, MAPF, EM); "best
calibrated" replaced by the measured log loss and Brier score (the stationary
prior has the lowest ECE); the E6 ratio note; the exact bound in
Proposition 1; proposal maps, frozen and live risk defined; Table 2 caption
defines v1, v2, ES and the study IDs; RQ1–RQ4 named in the introduction and
used as Discussion headings; a section roadmap; lead paragraphs for M2 and M3;
symbol clashes (Wait margin μ, ES noise z, exploration ε, pseudocount ν, J_w
index j, idle time t^idle_i); captions state direction, what is held fixed and
n; "higher load" made "heavy load" throughout; the tabular-Q attribution
(diagnostics-v1: learned comparisons in 0.3% of real choices, an unseen action
in 87.7%; rewards are at most zero, so an unseen action's default of zero is
never lower than a learned value); the tabular v2 diagnosis (its queue key caps
at five; it waited in 67.8% of assignable decisions at 0.22 and ended with
10.7 unfinished tasks against 5.9); the E9 overload note; a background
paragraph on DQN, semi-MDPs, ES, EM and CBS; a forward-filter algorithm box;
why ES in related work; Table `tab:e2` (Baum–Welch fits per noise level).

Not done, with reasons: an oracle-share column (the text gives the shares; the
table is frozen); an M3 picture in the worked example (needs planner
internals); an E9 rerun at 0.01 (no new experiments; the overload is stated);
a full section reorder (the course allows another order; a roadmap was added);
uniform card labels (the cards keep their fields; the filter pseudocode was
added).

The E5b decision rule was written into the paper before any E5b run and sent
to the drop-15 session, which implemented it as written.

## E5b

All 2,870 evaluation windows completed. The selected ES learner wins two
of nine primary cells (small-map near-capacity and heavy load), with seven
ties and no losses. The five-win target is not met. Full results are in the
[Drop 15 handoff](drop-15_codex.md) and final paper.

## Checks and build

The original review was preserved in `6c909ab`. The completed paper build,
number check and independent data audit are recorded in
[Codex's completion handoff](drop-18_codex.md).

## Final independent review (Claude, December 14)

Adithya asked Claude to finish drop 18 after Codex's `6da3057`. Claude
rechecked the evidence without using Codex's audit script:

- **Gate.** Recomputed from `results/paper/m2/e5b-v1/episodes.csv` alone:
  per seed, the mean of ES's three checkpoints minus risk-aware greedy,
  exact sign tests with ties left out, Holm over the nine cells. Every
  mean, W/L/T count and p-value matches `gate.csv`: 2 wins, 0 losses,
  7 ties.
- **Selection.** Recomputed from the twelve `validation.csv` logs: each
  run's selected checkpoint is its best validation reward, and ES wins
  (mean −1699.75, Double DQN v2 −1873.25). E5b loaded exactly those
  checkpoints; the v1 checkpoints are the same files E5 used.
- **Provenance and settings.** Training ran clean at `cc4fd47` and E5b
  clean at `69e6353`. Fleet, candidates, warm-up, horizon, WHCA* window,
  risk weights and timeouts equal E5's. `cf510cc` equals drop 15's
  reviewed patch line for line.
- **"Learns when to wait."** In the decision logs, every ES assignment
  (all maps, loads and risk conditions) picks risk-aware greedy's robot.
- **Paper.** Every new E5b number is generated or checked by
  `check_numbers.py`; all 22 figures and 25 tables match the source map in
  `paper/README.md`. All 32 pages were rendered and inspected, and every
  figure was checked at full size; pages 30–32 are sparse end-of-appendix
  float pages (cosmetic only).

Fixed in this review:

1. `scripts/fresh_clone_check.sh` crashed at the paper-build step under
   macOS's bash 3.2 (`"${PAPER_MODE[@]}"` on an empty array with `set -u`).
   Every earlier step had passed. Fixed with the `${A[@]+"${A[@]}"}` form.
2. The paper did not say how little power the warehouse cells had. Added,
   with a data-derived check: each has ten seeds, exact ties leave the sign
   test, and in three of the six cells at most four seeds differed, so even
   an unadjusted test could not reach p < 0.05.
3. `docs/completion_plan.md` said the request to finish covered merging to
   `main` and tagging. It now says each merge, the tag and any push need
   Adithya's explicit OK.
4. A read-through of the whole paper against the course brief and the
   committed results. Changes:
   - **Capacity.** The protocol called the capacity pilot's estimates each
     map's saturation throughput. They are the highest throughputs on
     finite grids (0.12–0.28 tasks/tick on the small map, 0.008–0.024 on the
     proposal maps), and E5 and E5b measured somewhat higher proposal-map throughput
     at load 0.05. The text now says so, and `check_numbers.py` checks the
     grid ranges, the estimates and that comparison.
   - **Claims.** The abstract now says the non-learned Wait rule achieved
     much of ES's reduction. The high-β failure is described as a flaw of
     the window objective, shown by single-robot replays, with
     Proposition 1 as a one-robot condition, not a general proof. The
     introduction now matches the conclusion: none of the proposal's four
     hypotheses is supported as stated.
   - **Methods.** A Busy-robot Wait card for the hand rule that E5b uses as
     a control. The ES return difference is now D, so it no longer clashes
     with the distance d. Holm's adjustment is explained in words. The
     final-training loads are stated and checked. The Appendix A posteriors
     are now ψ (γ is the discount), and the Q definition no longer carries
     μ (μ is the Wait margin).
   - **Results.** Nearest greedy had slightly lower mean backlog than
     risk-aware greedy at all three small-map loads; the text says so and
     keeps risk-aware greedy as the prespecified reference. The stationary
     prior's lowest ECE is explained (a forecast that matches the state
     frequencies is calibrated almost by construction) and checked. E9
     wording limits the risk-placement finding to the focused cases.
   - **Citations.** Coupled HMMs now cite Brand, Oliver and Pentland (1997),
     checked through its DOI. Holm (1979) was not added because its DOI
     lookup failed; the method is explained in words instead.
   - **Tables and figures.** Table 23 now groups thousands and shows signs.
     Table 24 marks the E9 extension seeds as reserved and unused. Appendix E
     now names Figure 22 and Table 25 instead of "the following plot".
     `paper/figures.py` fixes four overlaps: the Figure 16a legend over its
     title, panel (b) text running into panel (c)'s row labels in Figure 5,
     a "1 of 10 capped" note crossed by a line in Figure 11, and an off-axis
     value in Figure 18, now printed as −2,556. Regenerating every figure
     changed only those four.

   Left as is, on purpose: Table 14 counts W/L/T and Table 21
   wins/ties/losses, and each caption defines its order; float placement
   (the AAAI template forbids changing float parameters, so pages 30–32
   stay sparse); h names both the A* heuristic and the commit length, and
   each is defined where it is used.

Fresh-clone check (`scripts/fresh_clone_check.sh --tex-bin …`, scratch
clone of `6da3057` with the fixed script): all 22 steps passed, including
474 tests, ruff, every smoke run, the E5b audit (952 hashes, 484
comparisons), byte-identical regeneration, the number check and the paper
build. A second run, before committing, checked a scratch commit holding
every change in this commit apart from later edits to this handoff file:
all 22 steps passed again, including byte-identical regeneration of every
figure and the paper build.

## Merge of Minseong's PR #2 (December 14)

Minseong merged PR #2 into `origin/main` at 17:49 (`61cb9d9`, merged as
`3bf91e8`). It edited the older paper on `main`: the date line, the
Contributions draft marker, and new MDP/Bellman and A* background text. This
branch now merges `origin/main`:

- **Date line.** His "Final report, December 2026" already matched ours.
- **Background.** Our revised Background already defines MDPs and A*, and
  cites Hart, Nilsson and Raphael (1968). The merge adds his Bellman
  optimality equation, inline, and defines the next state s′. His other A*
  points are already in the paper: f = g + h and admissible and consistent
  heuristics (Background); BFS distances as the planners' heuristic (M3
  section); and waiting in space-time search (CA* card, Figure 5).
- **Bibliography.** His `hart1968` entry duplicated ours and was dropped.
- **Draft marker.** Kept. PR #2 had no reviews or comments, so it shows only
  Minseong's view; the marker comes out when Adithya confirms that each
  author accepts their statement.
- **Layout.** Figure 5's source now sits just before the M3 heading, so every
  figure, table and algorithm keeps its page; the build has no overfull
  boxes.

## For the team

- The Contributions section keeps its "[Draft…]" marker until each author
  confirms their statement. Confirmation remains pending; Minseong removed
  the marker on `main` in PR #2, without review. After the marker
  and any statement changes, rebuild and look at pages 24–26 again: the left
  column of page 25 has a gap above "Lessons by module".
- The final-labelled PDF and submission tag await factual author confirmation.
- The M2 statement names tabular Q, DQN, Double DQN and E4–E5 only. The
  authors should decide how the statements describe the revised learners and
  E5b (drops 14–18).
- Merging into `submission-drops` and `main`, the `v1.0-submission` tag and
  any push each need Adithya's explicit OK.
