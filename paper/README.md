# Final-paper workspace

The AAAI-27-format course report: `main.tex` with `references.bib`, the
unchanged official style files in `vendor/` (download source and hashes in
`vendor/provenance.json`), paper-sized figures in `figures/`, and build, figure and number-check scripts.
The Drop 1 [outline](outline.md) records the original content plan.

- [Completion plan](../docs/completion_plan.md): the current release checklist
  and the history of the original studies and final revision.
- [Proposal](../docs/proposal.pdf) and [course requirements](../Project_description):
  the sources for the report's scope and deliverables.
- [Public code repository](https://github.com/adithya7anand/mapf-warehouse):
  the paper links to it; Drop 10 adds the final release identifier.

## Paper revision

The paper separates **One Loop, Three Modules**, **Background**,
**Related Work**, and **The Shared Risk Map**, then explains each module with
method cards and pseudocode. Interface, notation, comparison and illustrative
demo tables support the narrative. The original Baum–Welch and ECBS algorithm
boxes now appear in the appendix, after the references.

The original E1–E9 results remain frozen. The revised assignment study, E5b,
uses fresh evaluation seeds, a separately selected learner, and its own
prespecified decision rule. Pilot results stay in Appendix C as design
evidence. The final v2 learning curves use all three training seeds, with
equal simulation and checkpoint budgets across learners.
See the [drop-16](../docs/handoff/drop-16_codex.md),
[drop-17](../docs/handoff/drop-17_claude.md) and
[drop-18](../docs/handoff/drop-18_claude.md) handoffs for the revision history.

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
# After every author confirms the contribution statement and all placeholders
# have been resolved, require a submission build:
python3 paper/build.py --final --tex-bin /path/to/texlive/bin/<platform>
```

`build.py` checks the vendor style hashes, runs PDFLaTeX/BibTeX/PDFLaTeX/PDFLaTeX
(plus up to three more PDFLaTeX passes until cross-references settle) with
fixed `SOURCE_DATE_EPOCH`, and fails on overfull boxes, undefined references
or BibTeX warnings. The same sources give a byte-identical PDF. It writes `build/build_manifest.json` with the
source commit, a dirty-tree flag, the TeX version and the SHA-256 of every
repository file that PDFLaTeX read, including each figure. Tectonic is not
supported. `--final` refuses unresolved result placeholders and the author
contribution draft marker. The Drop 8 build used TinyTeX 2026.11 (TeX Live 2026) unpacked under
the ignored `tmp/` directory; any TeX Live 2026 PDFLaTeX should work.

## Figure and table sources

Data paths below are relative to `results/paper/` unless they begin with
`configs/` or `docs/`. Figure options append to `uv run python paper/figures.py`.
Build means `python3 paper/build.py`; number check means
`uv run python paper/check_numbers.py`. The LaTeX labels remain stable if
pagination changes. Demo replays must match the archived trace before plotting.

| Figure | Content | Source | Generator |
|---|---|---|---|
| 1 (`fig:system`) | Shared loop | Simulator design; TikZ in `main.tex` | Build |
| 2 (`fig:maps`) | Study maps and segments | Study configs, MovingAI maps, segment mappings | `--only maps` |
| 3 (`fig:m1-loop`) | Risk and filtering illustration | Verified demo replay; `docs/explainer/assets/demo-trace.js` | `--only m1` |
| 4 (`fig:m2-decision`) | Assignment illustration | Demo trace, frame 3 decision using frame 2 risk | `--only decision` |
| 5 (`fig:whca`) | Reservation/conflict schematic | Diagram definition in `figures.py` | `--only whca` |
| 6 (`fig:e1`) | Estimator accuracy and calibration | `m1/drop04-heldout/means.csv` | `--only e1` |
| 7 (`fig:e4`) | Original learning curves | `m2/train-v1/report/learning_curves.csv` and manifest | `--only e4` |
| 8 (`fig:e5-diff`) | Original E5 backlog contrasts | `m2/e5-v1/report/comparisons.csv` | `--only e5` |
| 9 (`fig:rl-diagnostics`) | Original E5 decisions | `m2/diagnostics-v1/summary.csv` | `--only diagnostics` |
| 10 (`fig:e5b-gate`) | E5b selected learner and hand rule | `m2/e5b-v1/report/{gate,comparisons}.csv` | `--only gate` |
| 11 (`fig:m3-planners`) | Planning time and risk weights | `m3/heldout-v1/report/{e6_summary,e7_sweeps}.csv`, `m3/heldout-v1/live.csv` | `--only planners` |
| 12 (`fig:e7`) | Static finite-window failures | `m3/heldout-v1/report/e7_static.csv` | `--only e7` |
| 13 (`fig:e9`) | Integrated paired differences | `e9/primary-v1/report/paired.csv` | `--only e9` |
| 14 (`fig:e9-placement`) | Focused risk-placement results | `e9/secondary-v1/report/summary.csv` | `--only placement` |
| 15 (`fig:snapshots`) | Run snapshots | Verified demo replay | `--only snapshots` |
| 16 (`fig:headroom`) | Validation headroom and target noise | `m2/headroom-v1/{summary,target_noise_summary}.csv` | `--only headroom` |
| 17 (`fig:learning-v1-v2`) | Final learning curves | `m2/train-v1` and `m2/train-v2/train-*` curves/manifests | `--only learning` |
| 18 (`fig:pilot`) | Validation pilot differences | `m2/pilot-v2/evaluation/pilot_summary.csv` | `--only pilot` |
| 19 (`fig:hmm-model`) | Congestion-model schematic | `configs/experiments/e9_system.json`; TikZ | Build; number check |
| 20 (`fig:cbs-tree`) | CBS split schematic | Diagram definition in `main.tex` | Build |
| 21 (`fig:network`) | Revised scorer schematic | Learner architecture; TikZ in `main.tex` | Build; number check |
| 22 (`fig:e5b-all`) | All revised E5b policies | `m2/e5b-v1/report/comparisons.csv` | `--only e5b` |

| Table | Content | Source / checker |
|---|---|---|
| 1 (`tab:interfaces`) | Module interfaces | Implemented interfaces; `main.tex` |
| 2 (`tab:comparisons`) | Methods, baselines and references | Study design; `main.tex` |
| 3 (`tab:maps`) | Maps and loads | Map files, study configs, capacity selection |
| 4 (`tab:notation`) | Notation | Mathematical definitions in `main.tex` |
| 5 (`tab:demo-filter`) | Illustrative filtering | Demo trace; `check_demo()` |
| 6 (`tab:demo-assignment`) | Illustrative assignment | Demo trace; `check_demo()` |
| 7 (`tab:setup`) | Study design and original compute | Study configs and manifests; `check_setup()` |
| 8 (`tab:metrics`) | Metric definitions | Shared harness; `main.tex` |
| 9 (`tab:guarantees`) | Algorithm guarantees | Implemented algorithms and cited results; `main.tex` |
| 10 (`tab:e1`) | Estimation results | `m1/drop04-heldout/means.csv`; `check_m1()` |
| 11 (`tab:e2`) | Selected Baum–Welch fits | `m1/drop04-heldout/{fits.csv,selected_models.json}`; `e2_rows()` |
| 12 (`tab:e5`) | Original assignment results | `m2/e5-v1/report/summary.csv`; `check_m2()` |
| 13 (`tab:rl-diagnostics`) | Original decision diagnostics | `m2/diagnostics-v1/summary.csv`; `diagnostics_rows()` |
| 14 (`tab:e5b-gate`) | E5b confirmatory gate and hand-rule contrasts | `m2/e5b-v1/report/{gate,comparisons}.csv`; `e5b_table_rows()` |
| 15 (`tab:e5b-small`) | All small-map E5b policies | `m2/e5b-v1/report/summary.csv`; `e5b_table_rows()` |
| 16 (`tab:e5b-risk`) | Near-capacity risk conditions | `m2/e5b-v1/report/summary.csv`; `e5b_table_rows()` |
| 17 (`tab:e6`) | Planner scaling | `m3/heldout-v1/report/e6_summary.csv`; `check_m3()` |
| 18 (`tab:e8`) | CBS reference comparisons | `m3/heldout-v1/report/e8_suboptimality.csv`; `check_m3()` |
| 19 (`tab:e9`) | Integrated heavy-load results | `e9/primary-v1/report/summary.csv`; `check_e9()` |
| 20 (`tab:hypotheses`) | Original hypothesis outcomes | Original E1–E9 evidence; `check_summary_text()` |
| 21 (`tab:pilot`) | Validation pilot | `m2/pilot-v2/evaluation/pilot_summary.csv`; `pilot_rows()` |
| 22 (`tab:hyper`) | Final learner hyperparameters | Learner defaults and `configs/experiments/m2_train_v2_*.json`; `hyper_rows()` |
| 23 (`tab:final-checkpoints`) | Final selected checkpoints | `m2/train-v2/validation_winner.json`; `check_e5b_protocol()` |
| 24 (`tab:seeds`) | Seed splits | Protocol and study configs; `seed_rows()` |
| 25 (`tab:e5b-diagnostics`) | Revised decision diagnostics | `m2/e5b-v1/report/decision_diagnostics_summary.csv`; `e5b_table_rows()` |

Tables are typeset in `main.tex`. The number checker rebuilds numeric tables
cell by cell from their source records and checks every quoted result, setting
and sample size. Definitions and schematic diagrams are reviewed against the
implementation; they are not empirical observations. Original and revised
studies have separate tables and figures.

## Archive audit and clean-checkout reproduction

```bash
uv run python scripts/audit_e5b.py
uv run python scripts/check_e5b_reproduction.py
scripts/fresh_clone_check.sh --tex-bin /path/to/texlive/bin/<platform>
```

The independent E5b audit verifies source/input hashes against recorded Git
objects, checkpoint selection, matched scenario hashes, per-seed averaging,
bootstrap intervals, sign tests, Holm adjustment, failure accounting and
decision-recorder consistency. The report reproduction uses only committed
manifests and CSVs, without ignored case journals. The fresh-clone check also
runs the full tests, Ruff, all eight CLI smokes, the original study report
rebuilds, all paper figures, the number check and PDF build.

Author confirmation is recorded in the December 15
[Drop 19 handoff](../docs/handoff/drop-19_claude.md). Use `--final-paper` for
the confirmed submission build; it passes the build’s `--final` guard.
A successful build does not imply that Canvas submission occurred.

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
   draft must mark those statements in bold until then.
