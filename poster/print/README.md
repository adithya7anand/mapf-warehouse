# Print pack for the poster session

This folder makes the printed poster for the CS 5100 poster session on
Monday, 7 December 2026. One HTML file, [`print_pack.html`](print_pack.html),
holds all pages. A script prints it to PDF.

The course asks for 12 printed slides in a grid of 4 × 3. The slides must show
the problem, the algorithms with formal details (for example pseudocode), the
baselines, the results with analysis, and the plan to finish. This pack has
all of these. The earlier deck in [`../README.md`](../README.md) has no
pseudocode. Print this pack instead.

## What to print

| File | Pages | Content |
|---|---|---|
| `print_pack_A4.pdf` | 14, A4 landscape | Page 1: assembly guide (do not hang it). Pages 2–13: poster panels 1–12. Page 14: talking points. |
| `poster_panels_A3.pdf` | 12, A3 landscape | Panels 1–12 only, 1.41 times larger. |
| `print_pack_Letter.pdf` | 14, US Letter landscape | The A4 pages, fitted to Letter paper. |

Use these printer settings: landscape, colour, one side, scale 100% ("actual
size"). The pages already have the correct paper size.

## Build the poster

1. Print pages 2–13 of the A4 file, or all pages of the A3 file.
2. Put the panels in 3 rows of 4. The number in the yellow circle is the panel
   number. Page 1 shows the map.
3. Keep the white margins. Tape the pages together on the back.
4. The poster is approximately 119 × 63 cm on A4 and 168 × 89 cm on A3.
5. Print page 14 one time for each team member. Fold it along the dashed line.

## Panels

| Row | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|---|
| 1. Problem and setup | 1. Title, question, findings | 2. Formal model | 3. System loop (Algorithm 1) | 4. Methods, baselines, protocol, metrics |
| 2. Algorithms | 5. M1 HMM filter and Baum–Welch (Algorithms 2, 3) | 6. M2 assignment MDP and DQN (Algorithm 4) | 7. M3 rolling WHCA* (Algorithm 5) | 8. Windowed ECBS (Algorithm 6) and Proposition 1 |
| 3. Results and plan | 9. E1–E5 | 10. E6–E8 | 11. E9 | 12. Hypotheses, lessons, plan to finish |

Each algorithm panel has a "why" box. It gives the reason for each design
choice.

## Sources of the numbers

- Every result comes from [`paper/main.tex`](../../paper/main.tex). The paper
  takes its numbers from the frozen results in `results/paper/`. The poster
  adds no new results.
- The E9 plot in panel 11 is
  [`figures/fig_e9_primary_paper.svg`](figures/fig_e9_primary_paper.svg).
  [`make_figures.py`](make_figures.py) draws it from
  `results/paper/e9/primary-v1/report` with the plotting code in
  `paper/figures.py`. Only the file format changes, from PNG to SVG.
- The test count in panel 12 (413 tests) comes from a run of the test suite on
  6 December 2026.
- The worked example in panel 5 uses the illustrative default parameters of
  the code. It is not study data. The grid in panel 2 is an illustration, not
  a study map.

## Rebuild the PDFs

You need Google Chrome or Chromium and a network connection. The pages load
their fonts from Google Fonts.

Draw the E9 figure again (only if the E9 report changes):

```bash
.venv/bin/python poster/print/make_figures.py
```

Print the three PDFs:

```bash
python3 poster/print/build.py
```

The script first does a layout check. It stops if text goes past the bottom of
a panel or if a font does not load. Use `--force` to print anyway and `--out`
to write the PDFs to a different folder.

To look at the pages as images on macOS:

```bash
swift poster/print/render_pages.swift poster/print/print_pack_A4.pdf /tmp/poster-pages 1.5
```

### Change a panel

- Each panel sets its text size with `--fs` in its `style` attribute. All text
  in the panel scales with it. If the check finds an overflow, make `--fs`
  0.2–0.5 pt smaller for that panel.
- Open `print_pack.html?check=1` in Chrome to see the layout report at the end
  of the page.
- Other options: `?size=a4`, `?size=a3` or `?size=letter` sets the paper, and
  `?only=panels` leaves out the guide and the talking points.

## Checks

- The layout check passes for all 14 pages. Each panel has at least 1.9 mm of
  space below its text. All five fonts load.
- Each page of the A4 file was drawn as an image and examined. The A3 pages
  are 420 × 297 mm and the Letter pages are 279.4 × 215.9 mm.
- The numbers were compared with `paper/main.tex` by hand. No script does this
  check.
