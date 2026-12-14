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

## Drop-17 figures and tables

Drop 17 merged drop 14 (the v2 learners, diagnostics and pilots) into this
branch, aligned the v2 method cards with the committed code, and added the
figures and tables listed below. Pilot results stay in Appendix C as design
evidence. Red `\pending{}` markers still hold every E5b result. See
[the drop-17 handoff](../docs/handoff/drop-17_claude.md) for the checks behind
each new number and for the work left to drop 18.

Use Python 3.11 or newer in the project environment. To run the number check
from an isolated worktree with an existing environment, set `PYTHONPATH=src`
so source inspection uses that worktree's code. For example:

```bash
PYTHONPATH=src /path/to/project/.venv/bin/python paper/check_numbers.py
```

## Build

```bash
# Redraw the paper figures from committed files. The demo figures replay
# one short simulator run; the others read frozen study CSVs.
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

Data paths are relative to `results/paper/` unless they start with `configs/`.
"Demo replay" means
`docs/explainer/assets/demo-trace.js` rerun with the committed simulator; each
replayed frame must match the stored trace first.

| Paper item | Source data | Generator |
|---|---|---|
| Figure 1 (shared loop) | the simulator design | TikZ in `main.tex` |
| Figure 2 (maps) | the study small map; the MovingAI maps and segment files | `figures.py --only maps` |
| Figure 3 (M1 at one tick, filter at one cell) | demo replay | `--only m1` |
| Figure 4 (demo assignment decision) | demo trace | `--only decision` |
| Figure 5 (WHCA* conflicts and reservations) | no data: a schematic | `--only whca` |
| Figure 6 (E1 accuracy and calibration) | `m1/drop04-heldout/means.csv` | `--only e1` |
| Figure 7 (E4 learning curves) | `m2/train-v1/report/learning_curves.csv`, `m2/train-v1/manifest.json` | `--only e4` |
| Figure 8 (E5 learned minus greedy) | `m2/e5-v1/report/comparisons.csv` | `--only e5` |
| Figure 9 (real choices and waits) | `m2/diagnostics-v1/summary.csv` | `--only diagnostics` |
| Figure 10 (planning time, risk weight) | `m3/heldout-v1/report/{e6_summary,e7_sweeps,live}.csv` | `--only planners` |
| Figure 11 (E7 static failure) | `m3/heldout-v1/report/e7_static.csv` | `--only e7` |
| Figure 12 (E9 paired differences) | `e9/primary-v1/report/paired.csv` | `--only e9` |
| Figure 13 (E9 risk placement) | `e9/secondary-v1/report/summary.csv` | `--only placement` |
| Figure 14 (run snapshots) | demo replay | `--only snapshots` |
| Figure 15 (headroom) | `m2/headroom-v1/{summary,target_noise_summary}.csv` | `--only headroom` |
| Figure 16 (learning curves, v1 and v2) | `m2/train-v1` and `m2/pilot-v2/train-*` curves and manifests | `--only learning` |
| Figure 17 (validation pilot) | `m2/pilot-v2/evaluation/pilot_summary.csv` | `--only pilot` |
| Figure 18 (congestion model) | `configs/experiments/e9_system.json` | TikZ in `main.tex` |
| Figures 19–20 (CBS split, v2 scorer) | no data: schematics | TikZ in `main.tex` |

Drop 18 switches `--m2-v2` to `m2/train-v2` and Figure 8 to the E5b report.
`check_numbers.py` checks the Figure 18 labels against the configuration.

Tables are typed from the same report CSVs. `check_numbers.py` rebuilds each
results table cell by cell, recomputes every number quoted in the text from its
source file (rounding half up), checks design values against the committed
configurations, and fails if any number from the abstract through the appendix is not covered
by one of these checks (mathematical definitions and algorithm internals retain
the existing exclusions). The five frozen results tables and the two demo
illustrations are counted separately; the drop-17 maps, RL-diagnostics, pilot,
settings and seed-split tables are each rebuilt row by row and counted under their
own kind. The demo tables read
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
