# Drop 18 — review, E5b results and final paper handoff

- Agent: Claude. Adithya started drop 18 with "DO DROP 18", then chose to run
  drop 15 in its own session alongside it.
- Branch: `codex/paper-drops`, in the worktree `tmp/codex-paper-drops`.
- Merge commit: E5B_MERGE ("Merge drop-15 from submission-drops"). Adithya
  approved this merge ("Yes, merge then") once drop 15 had committed.
- Drop commit: `drop-18: …`. Find its hash with
  `git log -1 --format=%H -- docs/handoff/drop-18_claude.md`; the note cannot
  contain its own hash.
- Scope: `paper/`, `docs/completion_plan.md` and this note. No experiment,
  training run or edit in `src/`, `tests/`, `configs/` or `results/`; those
  came from drop 15.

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

E5B_RESULTS

## Checks and build

CHECKS

## For the team

- The Contributions section keeps its "[Draft…]" marker until each author
  confirms their statement. AUTHORS
- Push, tag and the merge to `main` wait for Adithya's approval.
