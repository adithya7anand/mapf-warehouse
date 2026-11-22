# M3-D5 — Proposal-map benchmark

## Scope

Benchmark the proposal's original MovingAI warehouse layouts and their
compatible scenario files. The runner compares input-order CA*/prioritized
planning, CBS on small agent sets, full-trip ECBS, and online rolling
WHCA*/ECBS. It can sweep window size `w`, commit interval `h`, ECBS weight,
and risk weight `beta`.

Each scenario instance is shared across planners. Successful path sets are
validated for exact agent coverage, endpoints, legal moves, traversable cells,
vertex conflicts, and edge swaps. Metrics include success, runtime, sum of
first goal-arrival times, makespan, and physical moves. CBS/ECBS high-level
search is capped at 250 expansions by default (configurable); cap exhaustion is
reported as a failed run and is not evidence of infeasibility.

## Reproduction

```powershell
uv run python .\examples\benchmark_m3_proposal_maps.py `
  --case warehouse_a path\to\warehouse_a.map path\to\warehouse_a.scen `
  --case warehouse_b path\to\warehouse_b.map path\to\warehouse_b.scen `
  --agents 5 --instances 3 `
  --window-sizes 8 16 --commit-steps 2 4 `
  --ecbs-weights 1.2 1.5 --risk-weights 0
```

Outputs go to `results/m3_d5_proposal_maps/benchmark.csv` and a companion
summary. Set `--output` to preserve multiple runs under different filenames.
The scenario file is read in order; consecutive groups of `--agents` valid
rows form each benchmark instance.

For a nonzero `beta` sweep, provide one time-indexed risk CSV for each case:

```text
row,col,timestep,risk
12,8,1,0.15
12,9,2,0.72
```

Use `--risk-case warehouse_a path\to\risk.csv`. Missing time entries hold
that cell's `t=1` value, or use zero if no `t=1` value exists. The included
[`generate_m3_d5_risk_snapshots.py`](../examples/generate_m3_d5_risk_snapshots.py)
creates reproducible one-step posterior snapshots using the default HMM and a
seed. The benchmark holds those snapshots constant throughout each route. They
are identified synthetic risk inputs, not time-varying forecasts. Timesteps
are relative to each rolling planner call.

## Inputs

The proposal's exact inputs are under `data/movingai/`:

- `warehouse-10-20-10-2-1.map` and its 25 `-random-N.scen` files
- `warehouse-10-20-10-2-2.map` and its 25 `-random-N.scen` files

The repository loaders verified dimensions of 161x63 and 170x84, passable
cell counts of 5,699 and 9,776, and 1,000 rows in each random scenario file.
The [official MovingAI MAPF benchmark page](https://movingai.com/benchmarks/mapf/index.html)
lists the same layouts and provides the random scenario archives.

## Initial results

Four bounded samples are saved in `results/m3_d5_proposal_maps/`:

- `initial_two_agent_sample.csv`: two agents, two instances per map, random
  set 1, `w=8`, `h=2`, ECBS weight 1.2, `beta=0`. All planners succeeded and
  had identical arrival costs in these low-conflict cases.
- `four_agent_parameter_sweep.csv`: one four-agent instance per map, sweeping
  `w={8,16}`, `h={2,4}`, and ECBS weight `{1.2,1.5}` at `beta=0`. All runs
  succeeded with equal arrival costs per map. Smaller `h` and larger `w`
  increased runtime in this sample.
- `eight_agent_random_replicates.csv`: eight agents on random scenario sets
  1-5 for each map. CA* succeeded on 9/10 instances; full-trip ECBS and both
  rolling planners succeeded on 10/10. Mean sum of arrival costs among
  successful CA* runs was 691.33, versus 663.90 for full-trip ECBS and rolling
  ECBS and 664.10 for rolling WHCA*. These are descriptive results from ten
  instances, not a statistical significance claim.
- `risk_beta_sensitivity_four_agents.csv`: four agents on random set 1 for
  each map, with `beta={0,2,5}`, `w=8`, `h=4`, and a seeded one-step HMM risk
  snapshot held constant. At `beta=5`, ECBS arrival cost rose from 341 to 351
  on map 1 and from 334 to 376 on map 2; rolling WHCA* returned no solution
  on both cases. At `beta=2`, rolling WHCA* also returned no solution on map 1.
  ECBS runtime rose from under 1.2 seconds at `beta=0` to about 29-31 seconds
  at `beta=5` under the 25-node cap. This shows a cost and runtime trade-off
  in these cases, not a general trend. CBS reference results are limited to
  the two-agent sample; it was omitted for four and eight agents.

The beta sample uses independent per-cell HMM processes, not a proposal-aligned
aisle-segment mapping or a changing forecast. The benchmark also does not model
congestion delays, throughput, service time, or observation coverage. Broader
scenario coverage and map-specific aisle segmentation remain necessary before
final proposal-level conclusions.

**M3-D5 status:** C0-C5 are complete for the bounded proposal-map evaluation.
The work includes fleet-size comparisons on scenario sets 1-10, one two-agent
case from every scenario set 1-25 on each map with CBS references, matched
segment-HMM/no-risk/oracle routes, and a risk-weight sweep. Results are
descriptive; only one selected instance per scenario file was used in C3, and
CBS was evaluated only for two agents. These results do not establish final
hypothesis claims.

## Verification

The runner CLI, lint, syntax, a temporary 5x5 MovingAI smoke case, official map
parsing, and all four samples were checked. The full project regression passed
**187 tests**. The temporary smoke case is excluded from the map results.

## Broader fleet-size comparison

An expanded sample used the first valid instance from each of random scenario sets 1-10 on each map: 20 map/scenario instances per fleet size and 60 distinct instances total across 4, 8, and 12 agents. All runs used `w=16`, `h=4`, ECBS weight 1.2, `beta=0`, and a 25-node high-level cap. CBS was omitted because the configured reference limit is three agents.

| Agents | CA* success | Full-trip ECBS success | Rolling ECBS success | Rolling WHCA* success |
|---:|---:|---:|---:|---:|
| 4 | 18/20 | 20/20 | 20/20 | 20/20 |
| 8 | 17/20 | 20/20 | 20/20 | 20/20 |
| 12 | 16/20 | 20/20 | 20/20 | 20/20 |

Median runtime by fleet size (seconds):

| Agents | CA* | Full-trip ECBS | Rolling ECBS | Rolling WHCA* |
|---:|---:|---:|---:|---:|
| 4 | 0.030 | 0.040 | 1.140 | 2.270 |
| 8 | 0.090 | 0.080 | 1.440 | 4.920 |
| 12 | 0.150 | 0.110 | 1.910 | 8.030 |

Mean sum of arrival costs among successful runs was 353.83, 694.29, and 1071.12 for CA* at 4, 8, and 12 agents; 353.90, 668.00, and 1037.50 for both ECBS variants; and 354.20, 668.50, and 1038.65 for rolling WHCA*. Median rolling WHCA* runtime rose from 2.27 s to 4.92 s to 8.03 s, while rolling ECBS medians were 1.14 s, 1.44 s, and 1.91 s. CA* failures were invalid vertex or edge-swap conflicts (2, 3, and 4 failures respectively). These results are descriptive, based on one instance per scenario file. The complete per-case outputs are `broader_4_agents.csv`, `broader_8_agents.csv`, and `broader_12_agents.csv`; the combined table and limitations are in `broader_fleet_comparison_summary.txt`.

The broader fleet comparison is complete for this bounded sample. Broader
scenario-row sampling (including sets 11-25) and CBS references on smaller
fleets remain open. No final statistical or proposal-hypothesis claim should
be based on this sample alone.


## M3-D5-C0 — Scope and baseline audit

### Proposal requirement

The proposal defines one hidden Markov congestion state per aisle segment. Robots in or next to a segment may provide noisy observations; missing reports are allowed. The estimator publishes each segment's `P(congested) + P(blocked)` risk on every cell in that segment. HMM parameters are shared across segments and learned from observation logs. The proposal names MovingAI maps `warehouse-10-20-10-2-1` and `warehouse-10-20-10-2-2`, but does not specify a deterministic geometric rule for segment boundaries, intersections, or cells at junctions.

### Existing implementation and evidence

- `src/mapf_warehouse/integration/risk_map.py` accepts a cell-to-segment mapping, maintains one HMM filter per segment ID, and returns the segment risk for member cells. Unmapped valid cells retain legacy independent-cell behavior; therefore a partial mapping does not fail loudly.
- `src/mapf_warehouse/simulation/environment.py` groups traversable cells by segment, generates one observation per group per step, updates one filter, and broadcasts that observation and hidden state to all cells in the group. It currently simulates full per-segment observation coverage, rather than robot-proximity reporting.
- `src/mapf_warehouse/integration/controller.py` routes using `RiskMap.risk`. Rolling WHCA*/ECBS accept time-indexed per-cell risk callbacks, so their cost interface can consume projected segment risk.
- `examples/evaluate_hmm_segment_alignment_d5.py` compares segment-level sequences to duplicated cell projections on a synthetic 4-by-8 open grid: four row segments, three data seeds, 100 observations, no missing readings, and one restart. The saved results show that duplicating exact copies multiplies the nominal observation count from 400 to 3,200 without adding independent evidence. This experiment does not use the proposal maps or evaluate routes.
- `examples/train_evaluate_hmm_segments_m1_c3.py` and its saved M1-C3 results also use a synthetic 5-by-8 layout with eight column segments. They validate shared-HMM learning and held-out estimates on that toy layout, not map-specific segmentation.
- The M3-D5 benchmark currently reads a cell/time risk CSV. `examples/generate_m3_d5_risk_snapshots.py` constructs `SimulationEnvironment` without `cell_to_segment`, so its proposal-map snapshots use independent per-cell HMM processes. Existing M3-D5 route results therefore do not demonstrate proposal-aligned segment risk.
- Current segment tests use a small mapped cell group and check shared hidden state, a single filter update per simulator step, and shared missing observations. They do not establish full map coverage, junction policy, risk projection across either proposal map, or route behavior from segment-derived risk.

### C0 gap register

1. **Map segmentation is unspecified.** Define and document a stable cell-to-segment mapping for both proposal maps, including intersections, turns, dead ends, and any traversable cells that do not belong to a simple aisle run. The proposal does not provide these boundary rules, so the project must state the chosen operational definition.
2. **Coverage needs an explicit acceptance check.** For each map, verify every traversable cell maps to exactly one segment, no obstacle maps to a segment, IDs are stable, and no traversable cell silently falls back to independent-cell behavior.
3. **Observation generation is idealized.** Current simulation produces one reading for every segment each step and broadcasts it to all member cells. Robot proximity and unobserved segments are not modeled. Either implement proposal-like report availability for this benchmark or clearly label the D5 study as full-coverage synthetic observations and keep sparse-report behavior as a limitation.
4. **No proposal-map segment-risk routing comparison exists yet.** Generate risk from one posterior per segment, project it to member cells, and compare no-risk, segment-HMM-risk, and oracle-risk routes on matched proposal-map cases. Validate each path and report route risk exposure alongside success, runtime, and path cost.

### C0 exit decision

C0 is complete: the relevant implementation, experiments, tests, proposal requirements, and remaining gaps are identified. No code or existing result files were changed in this audit. **D5-C1 should begin by defining and validating the two map-specific segment mappings**; only after that mapping passes coverage checks should it feed the existing `RiskMap` and proposal-map routing benchmark.

## M3-D5-C1 — Map-specific segment mappings

### Operational boundary rule

The proposal requires one latent congestion state per aisle segment but does not specify map boundaries or junction ownership. C1 adopts a deterministic straight-run rule: for each traversable cell, compare its maximal uninterrupted horizontal and vertical runs. Assign it to the longer run; ties go horizontal. Split segments at obstacles and wherever the selected axis changes. Thus a junction cell belongs to its longer straight aisle; a tie belongs to the horizontal aisle. IDs encode the axis and coordinates, so the mapping is stable for an unchanged map.

This rule treats wide cross-aisles as long horizontal runs and divides vertical runs where they meet those cross-aisles. It is the project's documented operational definition for these MovingAI layouts, not a boundary rule stated in the proposal.

### Coverage results

| Map | Passable cells | Obstacles | Segments | Horizontal | Vertical | Segment size min / median / max |
|---|---:|---:|---:|---:|---:|---:|
| `warehouse-10-20-10-2-1` | 5,699 | 4,444 | 1,201 | 21 | 1,180 | 2 / 2 / 159 |
| `warehouse-10-20-10-2-2` | 9,776 | 4,504 | 1,402 | 42 | 1,360 | 2 / 2 / 168 |

The generator validates exact traversable-cell coverage, excludes obstacles and out-of-map cells, and verifies each segment is connected and straight. The horizontal/vertical split reflects each map's long aisle runs and cross-aisles; short segments of size two are shelf-gap passages between cross-aisles.

Artifacts:

- `results/m3_d5_proposal_maps/segment_mappings/segment_mapping_warehouse-10-20-10-2-1.csv`
- `results/m3_d5_proposal_maps/segment_mappings/segment_mapping_warehouse-10-20-10-2-2.csv`
- `results/m3_d5_proposal_maps/segment_mappings/segment_mapping_summary.txt`

Reproduce with:

```powershell
uv run python .\examples\derive_m3_d5_segment_mapping.py
```

The implementation is `src/mapf_warehouse/benchmarks/aisle_segments.py`; focused checks are in `tests/test_aisle_segments.py`. The proposal-map routing benchmark does not consume these mappings yet; connecting segment posteriors to its cell/time risk inputs is M3-D5-C2.

**C1 verification:** the five focused mapping tests passed; the full project regression passed **192 tests**; Ruff passed on the new files. Repeated generation produced identical CSV hashes. A RiskMap smoke check updated one filter per segment and confirmed shared risk projected across all 5,699 and 9,776 passable cells, respectively.

**C1 status:** complete. Both proposal maps have deterministic, validated mappings. C2 consumes these mappings to generate segment-level HMM posteriors, project them to cells, and compare routes against matched no-risk and oracle cases.

## M3-D5-C2 — Segment-risk snapshots and matched routing

### Method

`examples/benchmark_m3_d5_segment_risk.py` loads each C1 mapping, updates one
HMM filter per segment in `SimulationEnvironment`, and projects posterior risk
to every mapped cell. It creates matched no-risk, segment-HMM, and oracle-risk
fields from the same generated hidden-state snapshot. Each field was held
static during route execution. The run used the learned M1-C3 model as the
estimator, the simulator's default model as the generator, 10 warm-up steps,
10% missing observations, risk weight 5, and two agents. Scenario sets 1-5 on
both maps contributed one instance each. Three planners were compared, for 90
rows total. Oracle exposure counts non-FREE destination cells on successful
routes; routes were checked for endpoints, legal moves, and conflicts.

### Results

| Condition | Planner | Success | Median runtime (s) | Mean SOC among successes | Mean oracle-risk exposure among successes |
|---|---|---:|---:|---:|---:|
| No risk | ECBS full-trip | 10/10 | 0.0271 | 175.3 | 87.7 |
| No risk | Rolling ECBS | 10/10 | 0.5190 | 175.3 | 130.4 |
| No risk | Rolling WHCA* | 10/10 | 0.6626 | 175.3 | 130.4 |
| Segment HMM | ECBS full-trip | 10/10 | 0.5998 | 180.7 | 18.9 |
| Segment HMM | Rolling ECBS | 10/10 | 4.5377 | 180.7 | 58.6 |
| Segment HMM | Rolling WHCA* | 0/10 | 0.6602 | — | — |
| Oracle | ECBS full-trip | 10/10 | 0.3659 | 182.5 | 15.1 |
| Oracle | Rolling ECBS | 10/10 | 2.2577 | 182.5 | 55.2 |
| Oracle | Rolling WHCA* | 1/10 | 0.6525 | 105.0 | 37.0 |

For full-trip ECBS, segment-HMM and oracle guidance reduced measured
congestion exposure relative to no risk, with a small increase in mean sum of
costs. Rolling ECBS showed the same direction with higher runtime. Risk-aware
rolling WHCA* often returned no route, so those results do not support a
reliable risk-benefit comparison. This is a planner failure signal and a
limitation of the C2 evidence. Across all conditions, 71 of 90 rows produced
valid routes; all 19 failures were rolling WHCA* under segment-HMM or oracle
risk. The 18-row smoke run produced 14 valid routes and is saved separately.

The snapshots are static, use full-coverage synthetic observations, and do not
model robot-proximity reports or risk changes during travel. The experiment
uses one instance per scenario file and is descriptive only; it does not
establish statistical significance or a calibrated real-world risk claim.

Artifacts:

- `results/m3_d5_proposal_maps/segment_risk_c2/matched_segment_risk_routing.csv`
- `results/m3_d5_proposal_maps/segment_risk_c2/matched_segment_risk_summary.txt`
- `results/m3_d5_proposal_maps/segment_risk_c2/` contains three risk snapshots per map.
- `results/m3_d5_proposal_maps/segment_risk_c2_smoke/` contains smoke outputs.

Reproduce with:

```powershell
uv run python .\examples\benchmark_m3_d5_segment_risk.py
```

**C2 verification:** the smoke and full 90-row experiment completed, paths
were checked by the benchmark validator, the full project regression passed
**192 tests**, and Ruff passed for the new C2 script. Repository-wide Ruff
reports 14 findings in existing or unrelated D6, recovery, and alignment
scripts; C2 did not modify them.

**C2 status:** complete as an executed matched benchmark, with the rolling
WHCA* risk failures explicitly retained as a limitation.

## M3-D5-C3 — Broader scenarios and CBS references

The broader run used all 25 available random scenario files for each proposal
map. One two-agent instance was selected from each file, producing 50 distinct
matched instances and 250 planner rows. Every instance used `w=8`, `h=4`, ECBS
weight 1.2, zero risk, and a 25-node high-level cap. CBS was included as the
small-fleet reference. The run therefore broadens scenario-file coverage but
still samples only one instance from each file.

| Planner | Success | Median runtime (s) | Mean SOC among successes |
|---|---:|---:|---:|
| CA* / prioritized planning | 49/50 | 0.0084 | 166.06 |
| CBS reference | 50/50 | 0.0270 | 166.90 |
| Full-trip ECBS, w=1.2 | 50/50 | 0.0260 | 166.90 |
| Rolling ECBS, w=1.2 | 50/50 | 0.5353 | 166.90 |
| Rolling WHCA* | 49/50 | 0.6209 | 166.06 |

The single CA* failure was an invalid conflict outcome; rolling WHCA* had one
no-solution result. These descriptive results show that the bounded CBS and
ECBS reference runs completed all selected instances. They do not establish
performance over all rows or all agent counts.

Artifact: `results/m3_d5_proposal_maps/c3_broader_cbs_reference.csv` with
`c3_broader_cbs_reference_summary.txt`.

**C3 verification:** 50 scenario files were processed, all 250 result rows
were written, and the full project regression passed **192 tests**. No code
changed in C3.

**C3 status:** complete for the stated sample.

## M3-D5-C4 — Segment-risk weight sensitivity

The sensitivity run reused C2's segment-HMM snapshots on the first five
scenario sets from both maps, with one two-agent instance per file (10 matched
instances). It swept `beta = 0, 1, 3, 5, 8` using `w=8`, `h=4`, and ECBS weight
1.2. The table reports rolling planner outcomes:

| Risk weight | Rolling ECBS success | Median runtime (s) | Mean SOC | Rolling WHCA* success | Median runtime (s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 10/10 | 0.5484 | 175.3 | 10/10 | 0.6721 |
| 1 | 10/10 | 1.1100 | 176.7 | 10/10 | 0.6826 |
| 3 | 10/10 | 2.4866 | 180.5 | 0/10 | 0.7711 |
| 5 | 10/10 | 4.4494 | 180.7 | 0/10 | 0.6748 |
| 8 | 10/10 | 8.1326 | 181.5 | 0/10 | 0.6444 |

Rolling ECBS solved all cases at every weight. Its mean sum of costs rose from
175.3 at beta 0 to 181.5 at beta 8, and its median runtime also increased.
Rolling WHCA* solved all cases at beta 0 and 1 but returned no solution for
every case at beta 3, 5, and 8. This shows a marked planner-specific sensitivity
to the current risk-cost/window interaction. The C4 runner records success,
runtime, and route cost but not per-route risk exposure; exposure comparisons
are available for beta 5 from C2 only. The sweep is small and descriptive.

Artifact: `results/m3_d5_proposal_maps/c4_segment_risk_weight_sensitivity.csv`
and its companion summary.

**C4 verification:** 130 rows were written for the 10 matched cases; the full
project regression passed **192 tests**. No code changed in C4.

**C4 status:** complete for the stated sweep.

## M3-D5-C5 — Final acceptance and handoff

### Acceptance checks

- Both C1 mappings cover every passable proposal-map cell exactly once: 5,699
  cells across 1,201 segments on map 1, and 9,776 cells across 1,402 segments
  on map 2.
- C2 produced 90 matched routing rows over 10 two-agent instances, plus
  segment-HMM and oracle snapshots for both maps. Route validity was checked;
  71/90 planner rows succeeded. The 19 failures were all risk-aware rolling
  WHCA* cases and are retained in the result data.
- C3 produced 250 rows over 50 map/scenario instances spanning all 25 scenario
  files for each map. CBS solved 50/50 two-agent cases.
- C4 produced 130 sensitivity rows over 10 matched instances and five risk
  weights. Rolling ECBS solved all cases; rolling WHCA* failed all cases at
  beta 3, 5, and 8.
- Scoped D5 Ruff checks passed. The final full project regression passed
  **192 tests**.

### Handoff limits

The risk snapshots use static, full-coverage synthetic observations and stay
fixed throughout each route. C2/C4 used one instance per scenario file and two
agents; C3 used one instance per map/scenario file and two agents. Risk-aware
rolling WHCA* is unreliable at the tested higher weights. The benchmark does
not model robot-proximity observations, changing risk during travel,
congestion-induced travel delay, throughput, or service time. Treat the output
as a reproducible proposal-map benchmark and sensitivity study, not as a
statistical or real-world safety claim.

Artifacts are stored under `results/m3_d5_proposal_maps/`; the implementation,
mapping rule, benchmark design, results, and limitations are documented in
this report. Module 1 files and behavior were not intentionally changed as part
of the C2-C5 work; the shared repository contains pre-existing Module 1 edits
that were left untouched.

**C5 status:** complete. C0-C5 acceptance evidence is consolidated here, the
artifact counts and CBS results were rechecked, scoped Ruff passed, and the
full 192-test regression passed.

