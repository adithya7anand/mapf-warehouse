# Drop 20: whole-project review and fixes — December 15, 2026

The review started from `7b9226d`, incorporating the prior paper/methods review
and PR #2. It covered the estimator, assignment policies and training,
routing, simulator execution, experiment storage and reporting, tests,
documentation, and the paper/reproduction workflow.

## Issues fixed

1. **Archived batches could lose their compact results on resume.** The shared
   runner and M3 runner rebuilt tables with empty metrics when terminal case
   results were missing. M1 could fail after modifying its manifest, or erase
   score rows when only evaluation results were missing. All three now check
   terminal results under the batch lock before changing recorded evidence.
   M2 evaluation uses the same guard. Interrupted attempts remain resumable;
   archived studies can still regenerate their reports from committed tables.
2. **Invalid HMM input could change or poison the belief.** Unknown or
   impossible observations now leave the existing belief intact. Nonfinite
   initial beliefs and overflowing normalization totals are rejected.
3. **Nonfinite path costs could look like an unreachable route.** Risk-aware
   A*, rolling WHCA*, and the assignment environment reject NaN/infinite risk
   weights and wait penalties at their public boundaries.
4. **Malformed learned weights could silently affect decisions.** ES checks
   parameter shape and finiteness before loading. Both DQN scorer versions
   validate all network arrays before applying any of them, preventing partial
   network updates on malformed input.
5. **Undiscounted truncated returns were used as complete warm-start targets.**
   At gamma=1 the unobserved tail never decays; those incomplete Monte Carlo
   targets are now excluded. Complete episode returns still work. The frozen
   experiments use gamma below 1, so this boundary fix changes none of them.
6. **Current documentation contradicted the author-confirmation record.**
   [Drop 19](drop-19_claude.md) records all three authors' confirmation on
   December 15. The stale contribution draft marker is removed and the joint
   work sentence now includes ES/E5b, as recorded there. Module ownership and
   the AI-assistance acknowledgment are retained.

## Verification

- All **493 tests pass**, including 19 added regression cases. The three
  archive tests were observed failing before the guard was implemented.
- `ruff check .` and the diff whitespace check pass (preserving the existing
  CRLF files).
- Replayed one frozen small-map, near-capacity case for **each of all 11
  assignment policies**: all **49 non-timing metrics per case** match the
  committed E5b evaluation exactly, including arrival/hidden-state hashes.
- Independent joint-state Dijkstra checked 200 seeded two-robot instances on
  2×3 maps with zero or one obstacle. All **185 solvable instances** satisfied
  CBS optimality, the ECBS 1.5 bound, valid movement and collision freedom;
  the 15 infeasible instances were excluded from the solver comparison.
- The paper number check passes: **116 claims, 195 facts** plus its table,
  experiment-design and other checks. A `paper/build.py --final` build passes
  with no unresolved references, overfull boxes or missing-character warnings.
- All **22 fresh-clone checks pass** for commit
  `501ff9c8f63476500db28da2a4c338cd4783a030`, including the 493 tests, Ruff,
  all eight CLI smokes, report regeneration, the 952-hash/484-comparison E5b
  audit, archive reproduction, paper figures, number checks and final PDF.
  Regenerated committed files are identical apart from permitted creation
  timestamps in report PDFs. Command:

  ```bash
  scripts/fresh_clone_check.sh --final-paper --tex-bin /path/to/texlive/bin --keep
  ```

- Rendered and visually inspected **all 32 pages** of the final PDF: no clipped
  text, overlapping content, missing figures or unresolved references found.
  Final PDF SHA-256:
  `6f8423dd42545d902bfb8ba33f11bc65c71448c72d462416304a7474d21c9d5c`.

The follow-up verification-record commit changes this handoff only; the
tested code and paper source remain the revision above.

No frozen configuration, checkpoint, result or numerical conclusion was
changed. Source provenance continues to identify the historical run commits;
the new guards apply to subsequent runs and resume attempts.

## Release boundary

This review prepares and verifies a local final paper. Publishing, merging to
`main`, tagging `v1.0-submission` and Canvas submission are separate release
actions. No remote publication or Canvas submission is claimed here.
