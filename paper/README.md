# Final-paper workspace

The AAAI-27-format course report: `main.tex` with `references.bib`, the
unchanged official style files in `vendor/` (download source and hashes in
`vendor/provenance.json`), paper-sized figures in `figures/`, and two scripts.
The Drop 1 [outline](outline.md) records the original content plan.

- [Completion plan](../docs/completion_plan.md): Drop 8 supplied the template,
  bibliography, build command and methods; Drop 9 adds the experiments,
  discussion, conclusion and contributions; Drop 10 verifies the release.
- [Proposal](../docs/proposal.pdf) and [course requirements](../Project_description):
  the sources for the report's scope and deliverables.
- [Public code repository](https://github.com/adithya7anand/mapf-warehouse):
  the paper links to it; Drop 10 adds the final release identifier.

## Build

```bash
# Redraw the paper figures from the frozen study CSVs (no simulation).
uv run python paper/figures.py
# Compile with PDFLaTeX and BibTeX; writes paper/build/main.pdf (ignored by Git).
python3 paper/build.py --tex-bin /path/to/texlive/bin/<platform>
```

`build.py` checks the vendor style hashes, runs PDFLaTeX/BibTeX/PDFLaTeX/PDFLaTeX
with fixed `SOURCE_DATE_EPOCH`, and fails on overfull boxes, undefined
references or BibTeX warnings. It writes `build/build_manifest.json` with the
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

Tables are typed from the same report CSVs and acceptance records:
[Drop 4](../docs/drop04_acceptance.md), [Drop 5](../docs/drop05_acceptance.md),
[Drop 6](../docs/drop06_acceptance.md) and [Drop 7](../docs/drop07_acceptance.md).
The paper rounds half up from the CSV values. Drop 10 adds an automatic check
of every quoted number.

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
