# Drop 1: baseline verification and planning handoff

**Prepared:** 2026-11-21; **reviewed:** 2026-11-22
**Branch:** `submission-drops`
**Starting HEAD:** `3a1da4e` (`drop-01`: repository hygiene)
**Status:** planning supplement verified; local commit approved 2026-11-23.

## Existing work preserved

The working tree was clean on entry. Git setup and the repository-hygiene pass
were already committed: `baseline-pre-drops` points to `210ac70`, and `drop-01`
points to `3a1da4e`. The latter removes obsolete copies/empty files, fixes the
recorded lint findings, moves the proposal to `docs/proposal.pdf`, and updates
project documentation. This supplement does not repeat that pass or move its
tag. It preserves the current ten-drop numbering and branch/checkpoint plan.

## Deliverables

| Artifact | Purpose |
|---|---|
| [Proposal traceability](proposal_traceability.md) | Requirements, implementation/evidence links, remaining gaps, owners, and drop assignments |
| [Scope and experiment budget](experiment_budget.md) | Bounded experiments, primary comparisons, stopping rules, metrics, and oracle semantics |
| [Paper outline](../paper/outline.md) | Section responsibilities, claim boundaries, and planned figures/tables |
| [Paper guide](../paper/README.md) | Distinguishes the planning outline from the final formatted paper |
| [Completion plan](completion_plan.md) | Existing schedule with this supplement and clarified execution/commit gates |

## Verification

- `.venv/bin/python -m pytest -q -p no:cacheprovider`: **245 passed**.
- `.venv/bin/ruff check .`: **all checks passed**.
- Relative Markdown links: **116 local links across eight new/updated Markdown
  files resolve** against the current working tree.
- `git diff --check` and a whitespace scan of new files: **passed**. New work
  is documentation only; no expensive experiments, model training, or
  final-paper build ran.

The first two checks verify the existing hygiene commit. They do not validate
the unimplemented experiment harness, future oracle extension, or future
planner corrections. The paper remains an outline, not a submission PDF.

## Local commit gate

The user approved local commits for the reviewed Drops 1–4 on 2026-11-23.
This supplement is recorded separately with the message:

```text
drop-01: define scope, evidence checklist and paper outline
```

The existing `drop-01` tag remains the hygiene checkpoint. The approval does
not authorize a merge, new tag or push. Later progress is tracked in the
[completion plan](completion_plan.md).

## Original handoff

Proceed to **Drop 2: routing correctness and stall measurement**, as numbered
in the checked-in completion plan. Confirm implementation defects with focused
cases before changing planner semantics; use the scope/budget supplement when
designing the later evaluation.
