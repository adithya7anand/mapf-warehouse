# Revised assignment experiment: E5b

E5b is a post-hoc extension of the frozen [E4–E5 study](m2_experiments.md).
It evaluates the four revised learners after the design and validation pilots
in Drop 14. E5 and E5b remain separate studies; the earlier results are not
overwritten or pooled with the new results.

## Frozen inputs

| Stage | Committed evidence | Source revision |
|---|---|---|
| Design, capacity and headroom pilots | `results/paper/m2/{capacity-pilot-v2,diagnostics-v1,headroom-v1,pilot-v2}` | Recorded separately in each manifest |
| Final training | `results/paper/m2/train-v2/train-*` | `cc4fd47` |
| Selected checkpoints and explicit case list | `results/paper/m2/train-v2/validation_winner.json`, `configs/experiments/m2_e5b_evaluation.json` | Frozen in `69e6353` |
| Held-out evaluation | `results/paper/m2/e5b-v1` | `69e6353` |

The manifests record clean-source provenance, per-file SHA-256 hashes,
configuration, software versions, attempts and runtime. The report has its
own provenance, separate from the simulation's provenance. The later
reporting fix in `cf510cc` preserves numeric-looking case IDs as text and
guards the winner/load inputs; it does not change any simulated transition.

## Learners and selection

All revised learners start from the same risk-aware greedy prior. Tabular v2,
DQN v2 and Double DQN v2 use semi-MDP targets and event-based Wait holds.
The ES residual searches only the 16 Wait weights: whenever it assigns, it
chooses risk-aware greedy's robot. Thus its learned decision is **when to
wait**, not which robot to assign.

Each learner has three training runs, seeded 10000, 10001 and 10002. Each TD
run uses 1,000 simulated episodes; each ES run uses 500 antithetic pairs,
also 1,000 simulations. The training loads are 0.08 and 0.22 on the small map.
Validation uses seeds 41000–41009 at those same loads. TD is validated every
50 episodes and ES every 25 pairs, giving every run 20 checkpoint choices.
The initial brief's suggestion to validate every 25 episodes for all learners
would give TD twice as many choices; the final protocol equalizes that budget.

Each run selects its highest mean validation reward, retaining the first
checkpoint on a tie. The warehouse-transfer learner maximizes the mean of
those three selected scores, with ties broken by the higher worst-seed score
and then the learner name. ES was selected: its mean was −1699.75, against
−1873.25 for the runner-up, Double DQN v2. Selection uses no held-out outcome.
The learning curves and selected episodes for all learners are retained.

## Held-out grid

Every episode uses four robots, live HMM risk, WHCA*, the same simulator
settings as E5, a 100-tick warm-up and a 600-tick measurement window. The
episode deadline is 600 seconds to accommodate parallel execution.

| Map | Arrival rates | Evaluation seeds | Policies |
|---|---|---|---|
| Small | 0.08, 0.2, 0.22 | 43000–43029 | Four controls; all three v1 and all four v2 learners |
| Warehouse Map 1 | 0.005, 0.01, 0.05 | 43000–43009 | Four controls and the selected ES learner |
| Warehouse Map 2 | 0.005, 0.01, 0.05 | 43000–43009 | Four controls and the selected ES learner |

The four controls are nearest greedy, risk-aware greedy, prior only, and the
busy-robot Wait rule. The last keeps greedy's robot choice but waits when a
busy robot's static arrival estimate at the pickup is shorter than the idle
candidate's distance; it uses the same Wait hold as the revised learners.
Each learned policy has three selected checkpoints, one per training seed.

At the near-capacity rate, each warehouse also compares risk-aware greedy
under no risk, assignment-only HMM risk, routing-only HMM risk, and the
current-state oracle. ES is additionally evaluated under no risk and the
oracle, with its selected checkpoints held fixed. HMM risk in both modules
is already in the main grid. This gives 2,870 cases: 2,250 small-map cases
and 310 per warehouse. The greedy-only capacity pilot selected the
near-capacity loads before any held-out run.

## Inference and failure accounting

The independent unit is the evaluation seed. First average a learner's three
training repeats within each seed, then compare policies on paired seeds.
Workload and hidden-congestion trace hashes verify that each pair shares its
exogenous scenario. Ticks, robots and training repeats are not extra test
replicates.

The prespecified confirmatory family consists of the validation winner
versus risk-aware greedy on **measurement backlog area** in the nine map/load
cells. Lower is better. Each cell reports the mean paired difference, a 95%
percentile bootstrap interval (10,000 resamples, seed 5100), seed-level
wins/losses/ties, an exact two-sided sign test and its Holm-adjusted p-value.

A cell wins only if its mean difference is negative and its adjusted p-value
is below 0.05. A significant positive difference is a loss; otherwise the
cell is called a tie, meaning no detected difference, not equivalence.
“Most cases” requires at least five of the nine cells to win. The confidence
intervals are unadjusted; the Holm decision uses the sign tests. This tests
sign consistency, not a null hypothesis about the mean difference itself.
All other comparisons, including ES against the busy-robot rule, are
descriptive and unadjusted.

Every case is retained. A missing, failed, timed-out or undefined metric
prevents inference for the affected complete seed group; comparisons do not
silently use a favorable subset. An incomplete confirmatory cell enters the
fixed Holm family with p=1. Completed-task service time can be undefined
when there are no completions; that is distinct from an unfinished
measurement window. Backlog at the horizon remains an outcome.

## Reproduce from the archive

From a clean checkout with `uv sync --frozen`, these commands need no new
simulation or ignored case journals:

```bash
uv run python scripts/audit_e5b.py
uv run python scripts/check_e5b_reproduction.py
uv run python paper/figures.py --only e5b
uv run python paper/figures.py --only gate
uv run python paper/check_numbers.py
```

`check_e5b_reproduction.py` rebuilds the report in a temporary folder and
compares it with the committed files. `uv run python -m
mapf_warehouse.experiments.m2_e5b --report` rebuilds it in place instead and
rewrites the report provenance in `gate.json`, so run it only after the check,
and use `git diff` to see what changed.

`audit_e5b.py` independently recomputes checkpoint selection, seed-level
means, every paired interval and sign test, the Holm gate and archive hashes.
It does not import the report generator. `check_e5b_reproduction.py` rebuilds
the report in a temporary directory from just the manifest, episode CSV and
decision CSV, then compares it with the committed report.

The historical full-run commands were:

```bash
# From the clean training source, before final training outputs existed:
for learner in tabular_v2 dqn_v2 double_dqn_v2 es_v2; do
  uv run python -m mapf_warehouse.experiments m2 --stage train \
    --config "configs/experiments/m2_train_v2_${learner}.json" \
    --output "results/paper/m2/train-v2/train-${learner}" \
    --purpose final --workers 2
done
# Select using validation only, then commit the checkpoints and case list.
uv run python -m mapf_warehouse.experiments.m2_e5b --write
# From the resulting clean checkpoint/config revision:
uv run python -m mapf_warehouse.experiments.m2_e5b \
  --run configs/experiments/m2_e5b_evaluation.json \
  --purpose final --workers 8 --budget-seconds 60000 --report
```

Use a separate checkout for a new simulation. The archived paths above are
immutable evidence. All runs restricted BLAS/OpenMP to one thread per process
(`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`VECLIB_MAXIMUM_THREADS=1`). Parallel scheduling changes runtime, not the
seeded policy and environment computations.
