# Final-paper workspace

The AAAI-27-format course report: `main.tex` with `references.bib`, the
unchanged official style files in `vendor/` (download source and hashes in
`vendor/provenance.json`), paper-sized figures in `figures/`, and build, figure and number-check scripts.
The Drop 1 [outline](outline.md) records the original content plan.

- [Completion plan](../docs/completion_plan.md): Drop 8 supplied the template,
  bibliography, build command and methods; Drop 9 adds the experiments,
  discussion, conclusion and contributions; Drop 10 verifies the release.
- [Proposal](../docs/proposal.pdf) and [course requirements](../Project_description):
  the sources for the report's scope and deliverables.
- [Public code repository](https://github.com/adithya7anand/mapf-warehouse):
  the paper links to it; Drop 10 adds the final release identifier.

## Drop-16 methods revision

The current draft separates **One Loop, Three Modules**, **Background**,
**Related Work**, and **The Shared Risk Map**, then explains each module with
method cards and pseudocode. Interface, notation, comparison and illustrative
demo tables support the narrative. The original Baum–Welch and ECBS algorithm
boxes now appear in the appendix, after the references.

The frozen E1–E9 result tables and author contribution statements are preserved.
Red `\pending{}` markers identify the revised learner design, its missing
validation/results, and the unresolved cause of the tabular-Q difference.
This remains a review draft, not a submission-ready claim about revised RL.
See [the drop-16 handoff](../docs/handoff/drop-16_codex.md) for verification,
source pointers and the work reserved for drops 17–18.

Use Python 3.11 or newer in the project environment. To run the number check
from an isolated worktree with an existing environment, set `PYTHONPATH=src`
so source inspection uses that worktree's code. For example:

```bash
PYTHONPATH=src /path/to/project/.venv/bin/python paper/check_numbers.py
```

## Build

```bash
# Redraw the paper figures from the frozen study CSVs (no simulation).
uv run python paper/figures.py
# Check every number in main.tex against its source file.
uv run python paper/check_numbers.py
# Compile with PDFLaTeX and BibTeX; writes paper/build/main.pdf (ignored by Git).
python3 paper/build.py --tex-bin /path/to/texlive/bin/<platform>
```

`build.py` checks the vendor style hashes, runs PDFLaTeX/BibTeX/PDFLaTeX/PDFLaTeX
(plus up to three more PDFLaTeX passes until cross-references settle) with
fixed `SOURCE_DATE_EPOCH`, and fails on overfull boxes, undefined references
or BibTeX warnings. The same sources give a byte-identical PDF. It writes `build/build_manifest.json` with the
source commit, a dirty-tree flag, the TeX version and the SHA-256 of every
repository file that PDFLaTeX read, including each figure. Tectonic is not
supported. The Drop 8 build used TinyTeX 2026.11 (TeX Live 2026) unpacked under
the ignored `tmp/` directory; any TeX Live 2026 PDFLaTeX should work.

## Figure sources

| Paper item | Source data | Generator |
|---|---|---|
| Figure 1 (information flow) | the simulator design | TikZ in `main.tex` |
| Figure 2 (E1 accuracy) | `results/paper/m1/drop04-heldout/means.csv` | `figures.py --only e1` |
| Figure 3 (E4 learning curves) | `results/paper/m2/train-v1/report/learning_curves.csv`, training manifest | `figures.py --only e4` |
| Figure 4 (E7 static failure) | `results/paper/m3/heldout-v1/report/e7_static.csv` | `figures.py --only e7` |
| Figure 5 (E9 paired differences) | `results/paper/e9/primary-v1/report/paired.csv` | `figures.py --only e9` |

Tables are typed from the same report CSVs. `check_numbers.py` rebuilds each
results table cell by cell, recomputes every number quoted in the text from its
source file (rounding half up), checks design values against the committed
configurations, and fails if any number from the abstract through the appendix is not covered
by one of these checks (mathematical definitions and algorithm internals retain
the existing exclusions). The five frozen results tables and the two demo
illustrations are counted separately. The demo tables read
`docs/explainer/assets/demo-trace.js`; their checker verifies the frame clock,
rounded risk projection, candidate costs, completion frame and the prior
risk snapshot along the actual static pickup paths. They are illustrations
from one validation run, not additional study evidence. The test suite runs it, so a paper edit that breaks a number
fails the tests. `../scripts/fresh_clone_check.sh` repeats all of this, plus the
report rebuilds and the build, on a fresh clone.

## Writing rules

1. Explain the implemented method, including deviations from the proposal.
2. Cite original method papers after checking their bibliographic details.
   Do not invent references or a page limit; the course sets none.
3. Generate figures and tables from frozen experiment artifacts only.
   Historical runs must not be pooled with revised experiments.
4. Report negative, failed, timed-out and censored results. A favorable
   hypothesis outcome is not a completion criterion.
5. Every numerical claim needs an artifact and a denominator. Every
   contribution statement needs confirmation from its named author; the
   draft marks those statements in bold until then.
