# Drop 3: shared experiment harness and statistics

**Verified:** 2026-11-23
**Branch:** `submission-drops`; existing HEAD `3a1da4e`
**Status:** implemented and verified; local commit approved 2026-11-23.

## Delivered

- One validated `EpisodeConfig` and `run_episode(config)` for the shared
  simulator, with model/checkpoint selection and explicit risk/oracle conditions.
- Fixed measurement horizons; completed-task service-time mean/P95; backlog,
  throughput, planning, delay, collision, stall, cap and sensing measurements.
- Configurable routing commit interval and ECBS weight; early replanning after
  goal changes or execution deviations; wall limits on routing and episodes.
- Four CLI profiles with fast smoke runs, versioned configuration/provenance,
  per-task/per-tick records, incremental attempts and source-checked resume.
- Paired bootstrap intervals, exact two-sided sign tests, missing-pair reporting,
  and shared PNG/PDF plotting style.
- Disjoint seed splits, a 120-case system grid, bounded timing/load pilots and
  historical compatibility checks. No held-out final cases have run.

The [harness guide](experiment_harness.md) defines the complete API, metrics,
commands and limitations. Module-specific E1–E8 learning/calibration/scaling
studies remain Drops 4–6 work; the profiles test the common infrastructure.

## Verification

| Check | Result |
|---|---|
| Full suite | **326 tests pass** (31 new harness tests) |
| Lint | `ruff check .` passes |
| Independent metric fixture | Fixed denominator, warm-up/drain boundaries, backlog area, service-time censoring and sensing denominators match hand-calculated values |
| Determinism and pairing | Repeated runs match non-timing metrics; task and hidden-state digests match across all four risk conditions |
| Routing commits | h=3 reuses planned moves; pickup/delivery changes and blocked movement invalidate the cached prefix |
| Failure handling | Routing/episode/budget timeouts, interrupted attempts, result recovery, no-overwrite and source/config mismatch checks pass |
| Statistics | Known exact sign-test result, ties, reproducible bootstrap, missing/invalid pairs and single-pair CI behavior pass |
| Four CLI smokes | Each completes well below the 30-second limit |
| Learned-policy adapters | DQN and Double-DQN checkpoints evaluate successfully without changing checkpoint files |
| Figure | Exported PNG/PDF inspected; pilot units and n=2 clearly labeled |

Commands used for the full gate:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
git -c core.whitespace=cr-at-eol diff --check
```

The whitespace setting respects existing CRLF files; the change does not
normalize unrelated source lines. No dependencies were added.

## Pilot findings and frozen protocol

All **24 batch pilot cases** completed their requested observation periods,
without timeout or unexpected error, in **244.0 summed runner-seconds**:

| Pilot | Cases | Purpose |
|---|---:|---|
| [Initial load pilot](../results/paper/drop03/load-pilot/) | 12 | Two maps × two validation seeds × three arrival rates, 20 warm-up + 200 measurement steps |
| [Capacity validation](../results/paper/drop03/capacity-pilot/) | 8 | Two maps × two additional validation seeds × two loads, using the saved learned C3 model and 100 + 600 steps |
| [Historical checks](../results/paper/drop03/historical-check/) | 2 | Existing Step 7 seed 7300 on map 1, no-risk and HMM-risk |
| [Map/interface probes](../results/paper/drop03/map-probe/) | 2 | Windowed ECBS, h=2 and estimator scoring on both proposal maps |

Initial 200-step windows often ended before jobs completed. The selected v1
protocol uses **100 warm-up steps and 600 measurement steps**, no drain, four
robots, WHCA* w=8/h=1 and arrival rates **0.005 and 0.05 tasks/tick**. Lower-load
validation left 0–2 unfinished tasks; higher-load validation left 24–29. The
lower load produces few tasks per seed, so ten evaluation seeds and explicit
service-time sample sizes remain important. These short checks do not prove
steady-state stability or adequate statistical power.

Capacity episodes took **13.8–25.1 seconds**. Projecting their mean over 120
cases gives **38.8 minutes**; twice their empirical P95 gives **99.8 minutes**,
within the planned two-hour system budget. This extrapolates WHCA*/HMM pilots;
other information conditions may cost more. The enforced batch ceiling stays
7,200 seconds, and any unrun cases will remain explicit.

The [protocol](../configs/experiments/protocol.json) reserves training seeds
10000–10002, validation seeds 9000–9004, and evaluation seeds 20000–20009.
The [E9 config](../configs/experiments/e9_system.json) contains exactly
2 maps × 2 loads × 10 seeds × 3 risk conditions = **120 unexecuted cases**.
It explicitly references the historical dense-trained C3 model. A later
validation-selected model/config revision must be versioned before final
evaluation; no held-out performance may drive that choice.

The [machine-readable report](../results/paper/drop03/summary/summary.json)
contains outcomes, projections and links by hash to the original manifests.
The [figure](../results/paper/drop03/summary/load_throughput_difference.png)
is a two-seed workload diagnostic, not evidence that one algorithm is superior.
Regenerate the report and PNG/PDF with:

```bash
.venv/bin/python examples/summarize_drop03_pilots.py
```

The runner originally wrote these pilots under `tmp/drop03-*`; completed
directories were moved intact into `results/paper/drop03/` for retention.
Manifests preserve the actual invocation, source/input hashes and dirty state
at execution. Later storage/provenance checks and new config files mean these
snapshots need not match the final working tree byte-for-byte. Resume refuses
such a mismatch; new runs get new directories. They are validation artifacts,
not final measurements from a committed release.

## Historical comparison

For the HMM-risk historical fixture, steps (**271**), arrivals/completions
(**4/4**), unfinished tasks (**0**) and reward (**−676**) reproduce exactly.
For no risk, arrivals/completions (**4/4**), unfinished count (**0**) and reward
(**−715**) agree, but the finish time changes from **297 to 310** steps.

An additional isolated diagnostic ran the same current harness with the
WHCA adapter from hygiene commit `3a1da4e`; it restored **297** steps. Thus the
adapter changes in Drop 2 account for this fixture's difference. The old
numbers remain historical; the new metrics are not forced to reproduce a
superseded route. The [diagnostic record](../results/paper/drop03/summary/legacy_adapter_check.json)
identifies the old module hash. Recheck it without modifying source:

```bash
.venv/bin/python examples/check_drop03_legacy_adapter.py --output tmp/legacy-check.json
```

This additional check took about seven seconds and is separate from the
24-case timing total. The complete pilot work is well below the one-hour
Drop 3 budget; correctness tests are outside the research-run allocation.

## Remaining scope and Git gate

Timeout enforcement currently targets the main thread on macOS/Linux; it does
not provide a hard kill for uninterruptible native code. Bootstrap helpers
operate on independent paired units, not a hierarchical training-seed model.
Sparse pilot samples do not establish scientific hypotheses. Full module
experiments, training, final figures and the paper remain later drops.

The user approved local commits for the reviewed Drops 1–4 on 2026-11-23.
The harness is recorded separately with the message below. No merge, new tag
or push is authorized.

```text
drop-03: add reproducible experiment harness and paired analysis
```

The original next step was **Drop 4: M1 estimation experiments**; see its
[acceptance record](drop04_acceptance.md) for progress. Final runs remain gated
on committed source/configurations and study review.
