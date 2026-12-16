# Drop 17 — figures, tables and v2 reconciliation handoff

- Agent: Claude. The shared brief assigned drop 17 to Codex; Adithya then told
  Claude to do it ("DO DROP 17").
- Branch: `codex/paper-drops`, in the worktree `tmp/codex-paper-drops`.
- Merge commit: `28ded41` ("Merge drop-14 from submission-drops"). It merges
  local `submission-drops` at `efa7a91` (drop 14). This is the one merge the
  brief allows.
- Drop commit: `drop-17: …`. Find its hash with
  `git log -1 --format=%H -- docs/handoff/drop-17_claude.md`; the note cannot
  contain its own hash.
- Scope: only `paper/` and this note changed. No experiment, training run or
  edit in `src/`, `tests/`, `configs/` or `results/`. No push, tag or other
  merge.

## Start-up

**Merge.** `submission-drops` merged with no conflicts. Right after the merge,
`check_numbers.py` passed and `tests/test_paper_numbers.py` gave 5 passed.

**v2 methods against the code (pending marks 1–5 resolved).** The "Revised
Learners (v2)" subsection (`sec:v2`) now describes the committed code in
`src/mapf_warehouse/assignment/{prior,semi_mdp,features,q_learning_v2,dqn_v2,es_v2}.py`
and `tests/test_m2_v2.py`:

- Residual prior: Q = κg + ΔQ, with κ = 0.01, Wait margin m = 1 and α = 5;
  untrained ΔQ = 0 reproduces risk-aware greedy (the prior-only control).
- Semi-MDP decisions at events, with Wait held at most 5 ticks and discounted
  accumulated rewards.
- 13 map-relative state features and 12 action features.
- Cards for tabular v2, DQN and Double DQN v2 (dueling residual, zero-start
  advantage head, value warm-up), and ES v2. The ES card says plainly that ES
  keeps greedy's robot choice and learns only when to wait (it searches the
  16 Wait weights of 25).
- Algorithm 3 (semi-MDP training) now follows the code; Algorithm 4 (ES with
  antithetic pairs and common random numbers) is new.
- The Experimental Method now has a "Revised assignment protocol (E5b)"
  paragraph: the greedy-only capacity pilot (seeds 42000–42004), the
  near-capacity rule (utilization at most 0.85), the validation pilot (train on
  seed 10000, select on 41000–41009, score once on 41010–41019) and the
  reserved E5b seeds 43000–43029.
- The comparisons table has a v2 row for M2.

Pending marks 6 (E5b results) and 7 (tabular attribution) remain for drop 18,
as the brief says.

## Figures

Every data figure comes from `paper/figures.py` and reads committed files.
`PYTHONPATH=src python paper/figures.py` regenerated all 32 files (16 figures,
PDF and PNG) byte for byte.

| Brief item | Paper figure | Generator | Notes |
|---|---|---|---|
| 1 System loop | Fig. 1 | TikZ | Module colors added; the caption explains them. |
| 2 Maps | Fig. 2, Table 3 | `--only maps` | Small map and both MovingAI maps with segments and sensing reach, from the files the simulator loads. |
| 3 Risk-map panels | Fig. 3 (a)–(d) | `--only m1` | Replays validation seed 9000 with the committed simulator. The replay matches all 60 stored frames (largest risk difference 5.0e-5, under the trace's 4-decimal rounding). |
| 4 Filtering over time | Fig. 3 (e) | `--only m1` | Cell (0,1), frames 1–30: reports, belief b(F), hidden state. |
| 5 M1 accuracy and calibration | Fig. 6 | `--only e1` | fig_e1 extended with an ECE row. |
| 6 Decision example | Fig. 4 | `--only decision` | Nearest and risk-aware cost per candidate, frame 3. |
| 7 Learning curves v1 vs v2 | Fig. 16 (Appendix C) | `--only learning` | Tested on train-v1 and pilot-v2. In the appendix while v2 is pilot data; marked pending. |
| 8 E5b RL minus greedy | Fig. 8 (E5 v1 data); Fig. 17 (pilot) | `--only e5`, `--only pilot` | One function serves both; drop 18 points it at the E5b report. |
| 9 Real choices and waits | Fig. 9 | `--only diagnostics` | From diagnostics-v1. |
| 10 WHCA* window | Fig. 5 | `--only whca` | Vertex conflict, swap conflict, reservation table. |
| 11 Planners and risk weight | Fig. 10, Fig. 11 | `--only planners`, `--only e7` | E6 timing and the E7 sweep with the Proposition 1 region. |
| 12 Risk value and placement | Fig. 12, Fig. 13 | `--only e9`, `--only placement` | E5b rows come later. |
| 13 Headroom | Fig. 15 (Appendix C) | `--only headroom` | Wait rule, α sweep and target noise. |

Appendix diagrams: congestion model (Fig. 18, TikZ, labels checked against
`configs/experiments/e9_system.json`), one CBS split (Fig. 19) and the v2
scorer (Fig. 20). Run snapshots: Fig. 14 (`--only snapshots`, demo replay).
`paper/README.md` maps every figure to its source and generator.

## Tables

Main text: interfaces (1), comparisons (2), maps and settings (3, new),
notation (4), demo filter and assignment (5–6), studies (7), metrics (8),
guarantees (9), M1 (10), M2 (11), RL diagnostics (12, new), M3 (13–14),
system (15), hypotheses (16). Appendix: validation pilot (17), v2 settings
(18) and seed splits (19), all new. `tests/test_paper_numbers.py` still sees
exactly five `table` checks: the new tables use the kinds `design`,
`diagnostic`, `pilot`, `setting` and `seed split`. The checker rebuilds their
rows from source files.

## Layout decisions

The first full build had 29 pages, and results floats drifted past the
Discussion. AAAI forbids changing float parameters, so I only moved float
sources and changed placement options:

- The comparisons table now sits in "One Loop, Three Modules", with a sentence
  that cites it; it was never cited before. The hypotheses table is cited in
  the Discussion and sits there.
- The studies table, metrics and guarantees tables print at the start of the
  Experimental Method; the full-width results figures are defined about a page
  before their text.
- Small results tables use `[tb]`; the two tall method tables use `[!t]`.
- Appendix floats are defined at the start of the appendix; column figures use
  `[!ht]` so they pack with the text.
- New one-line cross-references from the main text point to the appendix
  diagrams (Figs. 14, 18–20), and Appendix D has a short opening paragraph.

Result: 26 pages. Every results float is within about a page of its text, and
nothing follows the Conclusion except the references and appendices.

## New numbers and their checks

`check_numbers.py` covers every number in the new text, captions and tables.
New checks in `check_figures`:

- Maps: segment files cover exactly the free cells; long aisles are single
  segments on both proposal maps; the demo map equals the study small map;
  E5 loads match the E5 configuration; Table 3 rebuilt from the configurations.
- Demo replay: replayed frames equal stored frames within rounding; the seed
  is a validation seed; the frame numbers in the captions match the figure
  constants.
- E5 and diagnostics: 5 seeds and 3 training repeats per point; 95% paired
  bootstrap intervals; all 330 E5 episodes replay exactly; Table 12 rebuilt;
  the quoted real choices, DQN value gap (0.65%) and DQN waits.
- Routing: E6 bars complete (20 runs each); the E7 sweep uses 8 robots on 10
  instances; only β = 5 capped runs; the default β = 0.3.
- E9 placement: two seeds per map at load 0.05; all variants use risk-aware
  greedy and WHCA*; risk in routing lowers blocked entries on both maps.
- Headroom and target noise: seeds 41000–41009; the busy-robot Wait rule beat
  risk-aware greedy by 320.0 [136.8, 535.8] at load 0.2 and 435.3
  [253.5, 630.8] at 0.22; no α sweep point has an interval above zero; mean
  single-decision gain 0.56 against a standard deviation of 47.8 over six
  futures.
- Validation pilot: training seed, selection and scoring seeds; prior-only
  ties all 30 episodes; tabular v2 loses all 30; only ES v2 at load 0.2 has an
  interval above zero; Table 17 rebuilt.
- Settings and seeds: Table 18 rebuilt from the configurations and code
  defaults (Adam, the ε schedule override in `m2_train.py`, ES Wait weights);
  all seed splits are disjoint; Table 19 rebuilt.
- HMM diagram: every TikZ label equals the E9 congestion model; M3 and E9
  share it.

Checker summary: 93 claims, 129 constants, 156 facts, 5 tables, 2
illustrations and one each of design, diagnostic, pilot, setting and seed
split; no problems. (Drop 16 ended at 83 claims, 85 constants and 105 facts.)

## References

Added and cited: `salimans2017` (arXiv 1703.03864), `ng2000` (UAI 2000,
pp. 406–415), `crites1996` (NeurIPS 8) and `pardo2018` (ICML 2018, PMLR 80,
pp. 4045–4054). Sources checked: the arXiv page for `salimans2017`; the arXiv
record of the UAI paper for `ng2000` (its UAI report number gives the pages),
confirmed by mlanthology.org; the NeurIPS proceedings page for `crites1996`;
the PMLR page for `pardo2018`. DBLP refused automated access, so no DBLP
record was read.

- `crites1996` has no page range: I found pp. 1017–1023 only in secondary
  indexes, not on the publisher's page or the PDF. Its year follows the printed
  volume (1996); the NeurIPS site files it under 1995.
- Checked but not added: Bradtke & Duff 1995, Silver et al. 2018 (residual
  policy learning) and Wiewiora, Cottrell & Elkan 2003. The text did not need
  them: the semi-MDP step cites `sutton1999`, and the residual idea already
  cites `johannink2019` and `wiewiora2003` from drop 16.

## Checks and build

- `paper/check_numbers.py`: passed.
- `tests/test_paper_numbers.py` and `tests/test_paper_figures.py`: 8 passed.
- Full test suite: 447 passed (one pytest warning about an ignored alarm
  signal).
- `ruff check paper/*.py`: passed. The paper scripts were not ruff-formatted
  before this drop either; I left formatting alone.
- PDF: `paper/build.py` with the local TinyTeX built 26 Letter pages with no
  LaTeX warnings, undefined references or overfull boxes (16 underfull
  boxes). I rendered every page and inspected the main text and all new
  figures and diagrams.

## Remaining pending marks

1. v2 subsection: held-out E5b results for the v2 learners and the prior-only
   control (old mark 6).
2. E5b protocol: training budget, loads and held-out results (old mark 6).
3. E5: attribute the tabular difference (old mark 7). Table 12 now gives
   drop 18 the evidence: tabular Q had learned entries for its chosen and
   another valid action in at most 3.7% of real choices.
4. Table 12 caption: E5b rows for the v2 learners.
5. Fig. 8 caption: E5b adds the v2 learners.
6. Fig. 16 caption: final v2 curves from E5b training.

## For drop 18

- Point `figures.py --m2-v2` at `results/paper/m2/train-v2` and Fig. 8 at the
  E5b report; then move Fig. 16 into the M2 results if the final curves
  support a main-text figure.
- Add the E5b rows to Table 12 and Fig. 8, then remove the pending marks.
- Review the drop-16 sentence "Routing risk, not assignment risk, removed
  blocked entries." It rests on two seeds per map and may read as stronger
  than that.
- No sentence in this drop claims that RL beats greedy. The pilot numbers stay
  in Appendix C as design evidence.
