# Drop 9: paper experiments, results and conclusion

**Prepared:** 2026-11-25. **Branch:** `submission-drops`.
**Status:** **Full draft complete** (12 pages, clean build). Each author must
still confirm their contribution statement. On Nov 25 the user approved two
local commits: Drop 8's original files (`2b3c5bc`) and these Drop 9 changes.
Nothing is merged, tagged or pushed.

## Scope

Drop 9 turns the Drop 8 methods draft ([`paper/main.tex`](../paper/main.tex))
into a full course-report draft. It adds:

- an **Experiments** section with a setup table (Table 1) for all nine
  held-out studies, the shared inference rules and the hardware;
- results for M1 (E1–E3), M2 (E4–E5), M3 (E6–E8) and the integrated system
  (E9), each against its baselines, with failures and censoring retained;
- a statement and proof sketch of the lone-robot arrival bound
  (Proposition 1), which explains the historical high-`beta` failure;
- a hypothesis table (H1–H4), a discussion of where each method succeeds and
  fails, limitations, a conclusion, and draft contribution statements;
- a rewritten abstract and an introduction paragraph that states the findings;
- a TikZ information-flow diagram (Figure 1), the system figure the Drop 1
  outline planned.

No experiment, model, configuration or simulator code changed in this drop.
The E9 held-out runs belong to Drop 7 (results commit `37fb40f`) and are
recorded in its [acceptance record](drop07_acceptance.md).

## Main findings stated in the paper

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1: filtering beats last observation and prior, more so when sparse and noisy | Not supported | Known-parameter filter robust and best calibrated; gain not monotone; learned filter below the prior at noise ≥ 0.5 (E1–E2) |
| H2: DQN beats greedy assignment under heavy load | Not supported | DQN backlog above risk-aware greedy on all three maps, 5/5 seeds each (E5); E9 focused cases agree |
| H3: CA* fastest but fails most; windowed ECBS fewest delays at highest cost | Not supported | Windowed ECBS fastest per call with equal delays; CA* finished every E6 episode (E6, E8) |
| H4: risk map raises throughput; oracle gap measures uncertainty cost | Not supported | HMM risk cut blocked entries 14–28% and delays 7–11% but not throughput; oracle did not dominate (E9) |

The paper also states Proposition 1 (a lone robot with fixed risk reaches
its goal under rolling optimal windows when `beta * (rho_max - rho_min) < 1`)
with a proof sketch that covers commit intervals `h > 1`.

## Figures and tables

`paper/figures.py` redraws four result figures at AAAI text width from frozen report
CSVs only. It runs no simulation, training or planning. The redraws use the
same data and band semantics as the drop reports; at text width the original
multi-panel figures had 4–6 pt labels.

| Paper item | Source | Check |
|---|---|---|
| Figure 1: information flow | TikZ in `main.tex` | matches Algorithm 1 and the oracle definition |
| Figure 2: E1 accuracy | `results/paper/m1/drop04-heldout/means.csv` | requires all five seeds per point; compared visually with `e1_accuracy.png` |
| Figure 3: E4 learning curves | `results/paper/m2/train-v1/report/learning_curves.csv` and manifest baselines | requires all three training seeds per episode; compared with `fig_m2_learning_curves.png` |
| Figure 4: E7 static replication | `results/paper/m3/heldout-v1/report/e7_static.csv` | same cells, `n/a` entries and bound line as `fig_m3_e7_static.png` |
| Figure 5: E9 paired differences | `results/paper/e9/primary-v1/report/paired.csv` | marks pairs below the expected count |

Tables 2–5 copy values from the Drop 4–6 report CSVs, rounded half up (a few
E6 cells therefore differ in the last digit from the acceptance records,
which used binary-float formatting). Table 6 (E9) comes from
`results/paper/e9/primary-v1/report/summary.csv`; Table 7 summarizes the
hypothesis outcomes. Drop 10 still has to add the automatic number check named
in the [completion plan](completion_plan.md).

## Build and page count

```bash
uv run python paper/figures.py
python3 paper/build.py --tex-bin tmp/drop08/TinyTeX/bin/universal-darwin
```

The draft compiles with PDFLaTeX and BibTeX (TeX Live 2026 via TinyTeX) with
no overfull boxes, undefined references or BibTeX warnings, which `build.py`
turns into errors. It has **12 pages**: the content ends on page 11 and the
references end in a few lines at the top of page 12. The course sets no page limit, and the AAAI kit names none;
this drop does not invent one. All pages were rendered and inspected.
`build/build_manifest.json` now records the SHA-256 of every repository
file that PDFLaTeX read (via `-recorder`), including the five figure PDFs,
plus `figures.py`; the build directory stays ignored.

Checks: **408 tests pass** (three new tests render the module figures from
the committed CSVs, confirm the PDFs carry no creation timestamp, and refuse
an E9 report with a missing contrast). Repository-wide Ruff passes.

## Claims checked against the evidence

Every E1–E8 number in the paper was compared with its report CSV or
acceptance record. Three draft sentences were corrected before the build:
light-load backlog (tabular Q ties greedy on the proposal maps, so only DQN
and Double DQN have larger backlogs), the ECBS node-cap failures (the calls
were not shown to be consecutive) and `beta = 1` (cost changed by up to 0.9%,
not zero). The paper labels the three reasons for the DQN result as plausible,
because no ablation isolates them. The proof sketch extends the Drop 6
argument to commit intervals `h > 1` by shifting the whole committed prefix.

## Drop 8 status

The Drop 8 template, bibliography, build script and methods draft were
present but uncommitted when Drop 9 started, and the progress row still read
"pending". Their exact Drop 8 bytes were kept and committed separately as
`2b3c5bc`, before the Drop 9 changes; the committed `main.tex`, `build.py`
and `references.bib` match the hashes in Drop 8's own build manifest. The vendor style hashes match
`paper/vendor/provenance.json`. The reference-verification output named in
`tmp/drop08/verify_refs.py` (`paper/reference_sources.json`) is not present,
so this drop does not claim that the bibliography was rechecked online.

## Limits and open items

- Contribution and lesson statements are drafts. Each author must confirm or
  rewrite their own statement; the PDF marks this in bold.
- Drop 10 must still run the fresh-clone reproduction, add the number check,
  proofread and add the release identifier.
