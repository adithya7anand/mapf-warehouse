# Drop 18 — final results, review and release preparation

Codex completed the revision after Adithya requested that all remaining
work be finished and reviewed. Claude's existing review was preserved in
`6c909ab`; [its handoff](drop-18_claude.md) records the citation and methods
corrections. Audited E5b evidence was merged into the paper branch in
`00d083c` from result commit `c624297`.

## Completed work

- Integrated all E5b results, the prespecified gate, the non-learned Wait
  comparison, near-capacity risk conditions and decision diagnostics.
- Rewrote the abstract, discussion, limitations and conclusion around the
  measured outcome: ES helps on two small-map cells, while the “most cases”
  target and warehouse-transfer superiority are unsupported.
- Added four checked E5b tables and two generated figures. Final learning
  curves now use all three training seeds and an equal simulation axis.
- Corrected overclaims about calibration, tabular learning, diagnostic
  attribution, the ES score/gradient and the scope of the routing argument.
- Added independent raw-evidence and archive-reproduction audits; extended
  the fresh-clone release script. Pytest now discovers the real test suite
  without traversing ignored temporary worktrees.
- Updated the [complete source index](../../paper/README.md), root README,
  experiment record and completion plan. No new bibliography entries were
  introduced in this completion pass. The AI-assistance acknowledgement is
  retained.

## Validation record

The number checker passes: 107 result claims, 148 constants, 182 facts, the
five original result tables, four E5b tables, and all registered design,
diagnostic, illustration, pilot, seed, setting and training tables.
The independent E5b audit passed (952 hashes; 484 complete comparisons), and
all 12 report CSV/JSON files reproduce from the committed archive.

The PDF builds cleanly at 32 pages, with 22 figures and 25 tables. All pages
were rendered and visually inspected; the new results tables were also
checked at reading scale. No overflow, unresolved references or missing
glyphs remain. The clean-checkout release check is the remaining technical
verification; its observed result will be recorded before handoff.

## Author confirmation and submission

The only remaining draft text is the contribution-confirmation marker.
The shared brief explicitly requires each author to confirm their own
statement. That factual confirmation has been requested and has not been
received. `paper/build.py --final` refuses an unconfirmed draft, and
`fresh_clone_check.sh --final-paper` carries the same requirement into the
release check. No author statement was silently approved or rewritten.

The final submission tag and final-labelled PDF wait for that confirmation.
Adithya submits the PDF and code link on Canvas; this handoff does not claim
that a Canvas submission has occurred. The user's instruction to finish and
review the work authorizes the necessary technical integration.
