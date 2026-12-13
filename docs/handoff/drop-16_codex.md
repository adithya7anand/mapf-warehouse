# Drop 16 — methods rewrite handoff

- Agent: Codex.
- Branch: `codex/paper-drops`.
- Base: `9651cf9a42e783cf8004a33fb5362656b71f964d` (`origin/submission-drops`, drop 13).
- Drop commit: `drop-16: clarify shared-loop methods and algorithm variants`.
  Resolve its exact hash with `git log -1 --format=%H -- docs/handoff/drop-16_codex.md`.
  This note is inside that commit; embedding its own literal hash would change the hash.
  The final Codex reply reports the resulting hash as well.
- Local worktree: `/Users/adi/Projects/mapf-warehouse/tmp/codex-paper-drops`.
- Scope: drop 16 only. No merge, tag, training, experiment run, or drop-17 work.
  Only `paper/` and this `docs/handoff/` note changed.

## What changed

`paper/main.tex` now follows the requested fourteen numbered sections, followed
by unnumbered Contributions and Lessons, references, and appendices. It adds:

- A direct answer to “linked or separate?”, a contribution list, a full-width
  feedback-loop schematic, and an interface table. Tick timing and the original
  shared-transition algorithm now sit together near the beginning.
- Separate background and related-work sections. Alternatives explain the
  difference in problem or information requirements, without claiming unmeasured
  superiority over methods outside this study.
- A separate shared-risk section with the HMM equations, segment projection,
  assignment path sum, exact goal/non-goal routing cost, condition definitions,
  oracle initialization and timing, and limits of a binary current-state oracle.
- Two tables from the committed demo trace, explicitly labeled illustrative
  validation evidence. The paper uses the stored frame clock, not the array
  index or a mix of frame and decision tick. It identifies the pre-sensing
  assignment snapshot, separate probe cell, and observed completion frame.
- Method cards for all requested M1/M2/M3 methods, including static BFS and A*,
  explicit implementation variants, costs, guarantees and current findings.
- Rolling WHCA* and CBS pseudocode plus a visibly pending v2 training design.
  The original four algorithm boxes are retained exactly; Baum–Welch and ECBS
  are relocated to the appendix.
- Notation and “what each module compares” tables.
- The two requested overclaim fixes. E5 changes are confined to describing the
  tabular backlog difference as measured and adding its attribution placeholder.

The five frozen numeric result tables are byte-for-byte unchanged. The original
contribution statements, lessons paragraph and draft marker are unchanged.
All current results remain v1/frozen results; none is presented as a v2 result.

`paper/check_numbers.py` checks the new demo material and extends numerical
coverage past the bibliography command to the end of the appendix. Existing
mathematical/algorithm exclusions remain. The five study tables retain their
`table` count; the two demo tables are separately counted as `illustration`
checks, preserving the existing test's distinction/count for frozen tables.

`paper/README.md` describes the revision, pending work, checker scope, trace
provenance and isolated-worktree invocation. The historical outline remains
identified as the original plan. `paper/vendor/`, figures and `build.py` are
unchanged.

## Added numbers and provenance

All new measured numbers come from the already committed
`docs/explainer/assets/demo-trace.js`, read by `check_demo()`:

- Map shape, fleet size, validation seed and arrival rate from `warehouse` and
  `config` (small map, four robots, seed 9000, rate 0.15).
- Probe coordinates, reports, posterior free probabilities and cell risks in
  frames 2–6. The checker reconstructs every row and verifies the risk projection
  within the trace's rounding precision.
- Frame-3 candidate distances and path-risk sums; scores are calculated from
  those rounded features and the trace's assignment risk weight. Four decimal
  places are retained, so the cost table is reproducible from the trace itself.
- The selected robot, nearest-greedy counterfactual and frame-12 completion.
- The frame/decision offset and use of frame-2 risk for that decision. The
  checker invokes the branch's static pickup-path helper and compares each sum
  against the rounded grid, tolerating only the accumulated rounding difference.
  It also verifies that the probe is not on those paths.

No E5b value was invented. The unverified replay numbers named in the shared
brief were not added. Existing study claims still use their original checks.

## Implementation review notes

Reviewed the filter, Baum–Welch, M1 scoring baselines, assignment context and
path construction, greedy tie rules, tabular keys, neural targets, shared
execution, static distances, prioritized planning, WHCA*, CBS and ECBS.
Relevant entry points include:

- `src/mapf_warehouse/probabilistic/{filter,baum_welch,baselines}.py`
- `src/mapf_warehouse/experiments/m1_metrics.py`
- `src/mapf_warehouse/assignment/{environment,baselines,q_learning,dqn,double_dqn}.py`
- `src/mapf_warehouse/algorithms/{astar,distances,prioritized_planning,whca_star,cbs,ecbs}.py`
- `src/mapf_warehouse/experiments/{m3_routing,m3_study,runner}.py`

Details worth preserving during merge:

1. The E1 stationary baseline uses the stationary distribution, distinct from
   the initial prior. Last-observation scoring holds the single-report
   posterior through missing reports; it does not multiply the old report again.
2. Pickup paths use static A* with Manhattan distance and deterministic ties.
   Cooperative routing uses static BFS distances. A pickup risk feature is not
   a risk-optimized path or a commitment to the eventual M3 path.
3. CA* is tested only in the no-risk condition in the live routing study.
4. WHCA* accepts a safely parked goal before using its boundary objective;
   it is not described as exactly solving ECBS's joint window objective.
5. Baum–Welch retains per-time transition posteriors, so its stored smoothing
   data can scale quadratically in the number of hidden states per time step.
6. ECBS's exact low level/high-level focal variant, full-trip horizon limits,
   and absence of a lifelong bound are explicit. Full-trip ECBS does not support
   the non-goal wait surcharge.
7. A residual greedy action-value prior is not the state-potential shaping
   equivalence theorem. That distinction is explicit in the pending v2 section.

## New references and verification

Verified authors, title, publication venue/year and page range (where applicable)
using the following primary papers, publisher records or DBLP entries. No emails
or contact details were copied into the paper or this handoff.

| BibTeX key | Verification source | Use |
|---|---|---|
| `watkins1989` | [Cambridge thesis record](https://www.repository.cam.ac.uk/handle/1810/406035) | Original Q-learning thesis; thesis has no journal page range |
| `hart1968` | [Original article PDF](https://qn1-next.xuetangonline.com/17778617023263.pdf) | A* |
| `lee1961` | [DBLP record](https://dblp1.uni-trier.de/rec/journals/tc/Lee61.html), [original paper](https://janders.eecg.utoronto.ca/1387/readings/lee.pdf) | Classical wavefront/maze-routing formulation supporting the BFS explanation |
| `gordon1993` | [Original article PDF](https://people.bordeaux.inria.fr/pierre.delmoral/gordon-salmond-smith-1993.pdf) | Particle filtering and contrast with Gaussian filtering |
| `kaelbling1998` | [Original article PDF](https://people.smp.uq.edu.au/YoniNazarathy/Control4406_2014/resources/KaelblingLittmanCassandra1998.pdf) | Belief-state planning alternative |
| `kuhn1955` | [Wiley record](https://onlinelibrary.wiley.com/doi/pdf/10.1002/nav.3800020109) | Static batch assignment alternative |
| `okumura2019` | [IJCAI proceedings](https://ijcai.org/proceedings/2019/76) | PIBT alternative |
| `okumura2023` | [DBLP record](https://dblp.dagstuhl.de/rec/conf/aaai/000123.html), [author preprint](https://arxiv.org/abs/2211.13432) | LaCAM alternative; publisher site blocked direct retrieval |
| `wiewiora2003` | [Original JAIR paper](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/jair/pub/volume19/wiewiora03a.pdf) | Informed initialization; explicit limit on transferring its theorem |
| `johannink2019` | [DBLP record](https://dblp.org/rec/conf/icra/JohanninkBNLKLO19.html), [author preprint](https://arxiv.org/abs/1812.03201) | Residual learning analogy |
| `sutton1999` | [Original article PDF](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf) | Semi-MDP target |
| `wang2016` | [PMLR proceedings](https://proceedings.mlr.press/v48/wangf16.html) | Dueling value/advantage decomposition |
| `hester2018` | [Original AAAI paper](https://cdn.aaai.org/ojs/11757/11757-13-15285-1-2-20201228.pdf) | DQfD as future work only |

The related-work candidate list was treated as optional, not a requirement to
survey every named method. Selected alternatives cover each module. Auctions,
MILP, PBS, M*, ICTS and PRIMAL are not presented as evaluated methods or added
as unverified citations. Moore's earlier maze-search source was not directly
verified; Lee is cited as a classical formulation, not claimed to have invented
BFS first. The v2 overview uses one verified source per mechanism rather than
adding every candidate citation from the drop-14 plan.

## Validation and build

Run from the worktree root with Python 3.11+ and the project dependencies:

```bash
PYTHONPATH=src /Users/adi/Projects/mapf-warehouse/.venv/bin/python paper/check_numbers.py
PYTHONPATH=src /Users/adi/Projects/mapf-warehouse/.venv/bin/python -m pytest tests/test_paper_numbers.py -q
/Users/adi/Projects/mapf-warehouse/.venv/bin/ruff check paper/check_numbers.py
/Users/adi/Projects/mapf-warehouse/.venv/bin/python paper/build.py --tex-bin /Users/adi/Projects/mapf-warehouse/tmp/drop08/TinyTeX/bin/universal-darwin
```

- Number checker: **passed** — 83 claims, 85 constants, 105 facts,
  2 illustrations and 5 frozen result tables.
- Existing paper-number tests: **5 passed**. Ruff: **passed**.
- Additional temporary mutation checks: changing a demo probability, candidate
  cost, completion frame, or adding an unchecked number to the appendix all
  correctly failed validation. No test files were edited.
- Preservation check: all five frozen result-table bodies, all four original
  algorithm boxes and the entire contribution text match the base exactly.
- PDF: **built, 18 Letter pages**, using the existing local TinyTeX toolchain.
  `build.py` reports no overfull boxes, undefined/multiply-defined references,
  missing characters or BibTeX warnings. Some underfull spacing diagnostics
  remain; these were visually reviewed rather than suppressed.
- All pages rendered with Poppler and visually inspected. Diagram labels and
  the new tables were adjusted after the first inspection to remove overlap
  and excessive justification spacing.
- Output: `paper/build/main.pdf`; build manifest and review renders remain
  ignored local artifacts. The vendor template and frozen figure files retain
  their original hashes.

The host's bare `python3` is older than the project's supported version; use
`uv run python` or the project environment. No TeX installation was needed.

## Pending markers and next steps

Seven visible `\pending{}` calls remain, by design:

1. Reconcile the revised-learner subsection and algorithm with committed code.
2. Confirm prior scale, Wait margin, ties, initialization and prior-only equivalence.
3. Confirm semi-MDP decision eligibility, accumulated rewards and ending semantics.
4. Finalize neural/feature/tabular details and the stronger coverage/leak checks.
5. Confirm the v2 pseudocode against that implementation.
6. Supply revised validation, training budget, fresh evaluation seeds and E5b results.
7. Attribute the tabular-Q difference only after committed decision diagnostics.

Drop 17 starts only on Adithya's instruction. It can use the new interface and
comparison structure, but must read actual drop-14/15 artifacts before adding
revised figures. The demo trace has no true-congestion grid; replay or a clearly
pending panel is still needed for a true-state comparison.

Drop 18 must review/merge this branch, reconcile the v2 methods to what was
actually implemented (including any fallback), update E5/results/discussion/
abstract from the new evidence, finish captions and figure/table work, remove
all pending marks after resolution, obtain author confirmation, and repeat the
checks/build. No rewritten claim here establishes that revised RL beats greedy.
