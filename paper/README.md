# Final-paper workspace

This directory starts the final report's content plan during Drop 1. It does
not yet contain an AAAI-formatted or compiled submission paper.

- [Outline and writing assignments](outline.md): section goals, evidence
  sources, figure/table plan, and unresolved questions.
- [Completion plan](../docs/completion_plan.md): the active drop numbering
  and schedule. Drop 8 supplies the official template, bibliography, build
  command, and methods draft; Drop 9 completes results and discussion;
  Drop 10 verifies the release.
- [Proposal](../docs/proposal.pdf) and [course requirements](../Project_description):
  the sources for the report's scope and deliverables.
- [Public code repository](https://github.com/adithya7anand/mapf-warehouse):
  include this link and the final release identifier in the paper.

## Writing rules

1. Explain the implemented method, including deviations from the proposal.
   Describe planned work as planned until its implementation and evaluation
   exist.
2. Cite original method papers after checking their bibliographic details.
   The proposal's reference list is the starting point, not a substitute for
   verifying each citation. Do not invent references or a page limit.
3. Generate final figures and tables from the frozen experiment artifacts.
   Record the runner/configuration, source commit, input/model hashes, and
   seed set for each. Historical runs remain useful context but must not be
   pooled with revised experiments without a justified comparison.
4. Report negative, failed, timed-out, and censored results. A favorable
   hypothesis outcome is not a completion criterion.
5. Replace every `TODO` before the submission review. Every numerical claim
   needs an artifact and a denominator; every contribution statement needs
   confirmation from its named author.

## Build status

No LaTeX build is configured in this drop. During Drop 8, obtain the course's
specified official AAAI author kit, preserve its template requirements, and
add the actual sources and documented build command here. A successful
compile and visual PDF inspection are later acceptance checks, not claims
made by this outline.
