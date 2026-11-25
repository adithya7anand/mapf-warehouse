# Drop 10: reproducibility check, polish and release

**Prepared:** 2026-11-25. **Branch:** `submission-drops`.
**Status:** **Release checks complete.** A fresh clone reproduces the tests,
every smoke run, every report and paper figure byte for byte, the number check
and the paper build. Four steps remain, and none is automatic: each author
confirms their contribution statement; the final PDF edits; the
`v1.0-submission` tag with the merge to `main` and the push; and the Canvas
submission.

## Fresh-clone reproduction

[`scripts/fresh_clone_check.sh`](../scripts/fresh_clone_check.sh) clones a
committed revision into a new temporary directory and never writes to the
source checkout. It runs `uv sync --frozen`, the tests, Ruff, all eight smoke
runs (`system`, `assignment`, `routing`, `sensing`, `m1`, `m2`, `m3`, `e9`),
the report-only rebuilds of M1, M2, M3 and both E9 studies, the paper figures,
the number check and, with `--tex-bin`, the paper build. After the rebuilds,
`git status` in the clone must be clean; matplotlib report PDFs may differ
only in their `/CreationDate` entry, and the script confirms this byte by byte.

| Run | Revision | Outcome |
|---|---|---|
| 1 | `aa0fc2e` (end of Drop 9) | Everything passed except the paper build: from an empty build directory, the third PDFLaTeX pass still reported "Label(s) may have changed". |
| 2 | The exact Drop 10 tree, as a scratch verification commit on `aa0fc2e` | All 20 steps passed: tests, Ruff, 8 smoke runs, 5 report rebuilds and 4 figures byte-identical (23 report PDFs differ only in their timestamp), number check and build. The PDF's SHA-256 (`7782c76c…`) equals the working-tree build. |

Run 2 checked the Drop 10 changes before they were committed: the changed
files were copied, byte for byte, into a scratch clone and committed there
only. This record was completed after that run; it does not affect any check.

Run 1 found a real reproducibility bug: `build.py` stopped after three
PDFLaTeX passes, which is enough only when an earlier build's auxiliary files
exist. It now reruns PDFLaTeX until the cross-references settle (at most
three more passes). The PDF bytes are unchanged; a fresh build and the
earlier incremental build give the same SHA-256.

## Number check

[`paper/check_numbers.py`](../paper/check_numbers.py) ties every number in the
paper to a source file. It reads `main.tex` without comments and with
whitespace collapsed, then:

- rebuilds the five results tables (E1, E5, E6, E8, E9) cell by cell from
  their CSV files;
- recomputes **79 claims** in the text from CSV/JSON results and renders them
  with the paper's half-up rounding; each rendered snippet must appear verbatim;
- checks **88 facts** behind qualitative statements, for example that the
  known-parameter filter is never below the prior, that every stuck robot
  cycles alone with risk only, and that all E9 intervals for throughput
  include zero;
- reads **81 design constants** from the committed study configurations,
  manifests and learner defaults (seeds, loads, horizons, hyperparameters);
- fails on any number between the abstract and the bibliography that none
  of these checks covers. Display mathematics, algorithms and the TikZ
  drawing are definitions and are skipped.

[`tests/test_paper_numbers.py`](../tests/test_paper_numbers.py) runs it in the
test suite and shows that it fails on a changed text number, a changed table
cell and an unchecked new number.

The check found two errors in the Drop 9 draft, both fixed:

- **E6 delays:** the paper said live M1 risk cut WHCA*'s movement delays by
  19–23%. The 23% came from windowed ECBS (22.6%); WHCA*'s reductions are
  22.3% and 19.4%, so the sentence now reads 19–22%.
- **Interval format:** one interval lacked the space used everywhere else.

Two approximate statements became exact: E3's sparsest-setting accuracies
are now ranges (45.7–45.8% learned, 45.6–45.7% stationary), and the E9
lower-load throughput shows "no detectable change" (one seed differed by one
task on Map 2).

## Paper and documentation polish

- Proofreading fixed the code footnote's punctuation, one British spelling
  and added a forward reference from the M3 failure semantics to
  Proposition 1. No result changed.
- The [README](../README.md) now opens with the paper, its main findings and a
  table that maps each figure and table to its source file and command,
  followed by the report-only rebuild commands, the fresh-clone script and all
  eight smoke runs. It records the current test count and corrects the old
  statement that the oracle reaches only the planner.
- [`paper/README.md`](../paper/README.md) documents the number check and the
  build's extra passes.

## Checks

**413 tests pass** (five new number-check tests); repository-wide Ruff passes;
the number check passes; the paper builds cleanly to **12 pages** with no
overfull boxes, undefined references or BibTeX warnings.

## Remaining release steps

These need people or explicit approval and are not done by this drop:

1. **Author statements.** Each author confirms or rewrites their contribution
   statement in the paper's last section; then the bold draft marker goes.
2. **Final PDF edits.** Change the date line from "Full draft", name the
   release tag in the code footnote, and set the build status to final.
3. **Release.** Tag `v1.0-submission`, fast-forward `main` to
   `submission-drops` (`main` has no commits of its own), and push the branch,
   `main` and the tags to `origin`. The completion plan merges only at release.
4. **Submission.** Submit the PDF on Canvas by 15 December 2026, midnight.

After step 3, `scripts/fresh_clone_check.sh --source
https://github.com/adithya7anand/mapf-warehouse.git --ref v1.0-submission`
checks the published revision itself.

## Git handoff

On Nov 25 the user approved one local Drop 10 commit and chose to wait for
the teammates' contribution statements before the release. The tag, the
fast-forward of `main` and the push are therefore not done. Nothing is merged,
tagged or pushed.
