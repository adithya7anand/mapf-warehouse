# Poster

> **To print the poster, use the [print pack](print/README.md).** It has the
> formal model, the pseudocode and the reasons for each design choice, as the
> course asks. The deck below is the earlier version. It has no pseudocode.

This folder keeps the poster for the CS 5100 poster session. The poster has
12 slides with a 4:3 page size. You print each slide on one letter page in
landscape orientation. Then you tape the 12 pages in a grid of 3 rows and 4
columns.

The poster shows results from the [paper](../paper/main.tex). It adds no new
results.

## Layout

Read the poster from left to right and then from top to bottom.

| Row | Column 1 | Column 2 | Column 3 | Column 4 |
|---|---|---|---|---|
| 1. Problem and approach | 1. Title | 2. Problem | 3. System loop | 4. Methods and baselines |
| 2. Module results | 5. M1 filter (E1) | 6. M1 limits (E2, E3) | 7. M2 assignment (E4, E5) | 8. M3 routing (E6, E8) |
| 3. System and next steps | 9. High-β failure (E7) | 10. Full system (E9) | 11. Hypotheses | 12. Plan to finish |

Each slide has short speaker notes.

## Print the poster

The deck is private to its owner in Claude. The owner can share it from the
**Share** menu.

1. Open the deck in Claude.
2. Open the **Share** menu and then the **Export** tab.
3. Download the deck as a PDF.
4. Print the PDF on letter paper in landscape orientation, one slide on each
   page.
5. Tape the pages in slide order, in 3 rows of 4.

The repository does not keep the PDF.

## Files

| File | Content |
|---|---|
| `project/deck.json` | Slide order, sections, typefaces and the 4:3 page size |
| `project/deck.css` | Colors, type sizes and layout rules for all slides |
| `project/slides/<id>.html` | One slide. The `<aside>` element holds its speaker notes. |

These files are a copy of the Claude Slides deck on 25 November 2026. They are
not a standalone web page. The folder name `project/` is the same as the file
path in the deck. Because of this, you can publish these files back to the
deck without changes.

## Figures

The slides show four figures from the paper. The deck keeps a copy of each PNG
file, with the same bytes. The slides refer to each copy by its asset path.

| Asset path in the slides | Repository file | Slide |
|---|---|---|
| `/_blob/0d6a6a6866f8e03e45f5c05429f9f345` | [`fig_e1_accuracy_paper.png`](../paper/figures/fig_e1_accuracy_paper.png) | 5 |
| `/_blob/917359a949824cef96c41dba4d6c9caf` | [`fig_e4_learning_paper.png`](../paper/figures/fig_e4_learning_paper.png) | 7 |
| `/_blob/fdf07b09282d52318aa8761dee7d1f99` | [`fig_e7_static_paper.png`](../paper/figures/fig_e7_static_paper.png) | 9 |
| `/_blob/ce7b0c6d9387ef32ede98850765997d6` | [`fig_e9_primary_paper.png`](../paper/figures/fig_e9_primary_paper.png) | 10 |

## Sources of the numbers

| Slide | Numbers on the slide or in its notes | Source in the paper |
|---|---|---|
| 2 | 10% of reports drop; robots observe under 1% of segment-ticks | Table 1 caption (m = 0.1); E9 text |
| 4 | 2–16 robots | Table 1 |
| 5 | 58.4% and 46.2%; ECE 0.03 and 0.20; 22% and 46% | Table 2; E1 text |
| 6 | RMSE 0.019 and 0.260; 36 of 55 fits; 0.28–6.4%; 45.6–47.9% | E2 and E3 text |
| 7 | +466, +746 and +491 task-ticks | E5 text; Table 3 |
| 8 | Time per call and cost ratio for 8 robots; −8% and −6%; −30% and −24%; 6.8% | Table 4; E6 text; Table 5 |
| 9 | Risk range 0.96; 80 of 80 runs finished; 76 of 80 runs cycled | Proposition 1; E7 text |
| 10 | −14% and −28%; −7% and −11%; 83–93%; 7.8% | Table 6; Figure 5; E9 text |
| 11 | Outcomes of H1–H4 | Table 7 |
| 12 | 413 tests; release steps | [Drop 10 record](../docs/drop10_acceptance.md) |

## Checks

- A script looked for each number from the slides and notes in
  `paper/main.tex`. The script is not in the repository. Three numbers are not
  in the paper text as written:
  - ECE 0.20 is 0.199, rounded.
  - The 6.8% comes from the largest mean cost ratio in Table 5, 1.068.
  - The 413 tests come from the Drop 10 record.
- A browser preview drew each slide at 1440 × 1080 pixels with the deck fonts.
  No text goes past the bottom margin or out of its box. Each slide has at
  least 42 pixels of space below its text.
- The preview did not draw the arrows on slide 3, the icons on slides 2 and
  12, or the figures. Before you print, look at slides 2, 3, 5, 7, 9, 10 and
  12 in the deck.
