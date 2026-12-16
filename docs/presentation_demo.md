# Presentation demo

The demo executes the actual shared Python simulator, then saves its positions,
HMM risk estimates, assignment decisions and execution counters as an offline
animation. It reuses the experiment environment and policy builders; it does
not change the algorithms or any frozen study results.

## Run on the presentation laptop

From the repository root, with the existing environment installed:

```bash
.venv/bin/python examples/run_presentation_demo.py
# Equivalent with uv, requiring no network or dependency changes:
uv run --offline --no-sync python examples/run_presentation_demo.py
open tmp/presentation-demo/replay.html
```

The default output directory is ignored by Git. The script writes `trace.json`,
`snapshot.png` and `replay.html`. Rendering the HTML takes longer than executing
the 60 simulation ticks. The HTML embeds its frames and needs no server or
network. Keep these three files together as the offline fallback. Copy them to
a second location before the presentation; rerunning the command replaces them.
Use `--output tmp/presentation-demo-check` to preserve a previous run.

Running the command executes a new simulation and prints progress. Opening
`replay.html` plays the recorded run: say **“replay of the run we just executed”**,
or **“saved replay”** when using the fallback. The browser does not execute Python.
There is no live, step-on-frame GUI in this script. The older static routing
animations and the viva guide's JavaScript widgets are separate teaching tools.

## What the audience sees

- **M1:** colors show estimated `P(CONGESTED) + P(BLOCKED)`; the outlined probe
  cell shows its noisy or missing report and risk before/after filtering.
  A missing report still permits the HMM prediction step. Hidden truth is not
  displayed or passed to the operational policy.
- **M2:** the oldest queued task, eligible candidate robots, and the risk-aware
  greedy decision. This is explicitly **greedy**, not DQN or a training run.
  Assignment uses the belief available at the start of the tick; sensing then
  refreshes the belief used by routing.
- **M3:** rolling WHCA* with window 8, commit length 1 and risk weight 0.3.
  Circles and short trails show **executed motion**, not planned route prefixes.
  The panel reports planner calls, delays and blocked-entry attempts.
- **Outcome:** generated/completed/unfinished tasks and committed collisions.
  The run stops at its measurement horizon; it does not promise to drain the queue.

The default is a small synthetic 6 × 6 warehouse, four robots, seed 9000,
60 ticks and arrival rate 0.15. M1 loads the existing frozen learned model from
`results/hmm_segment_learning_m1_c3/learned_model.json`. This is a readable
mechanics demonstration, not a proposal-map benchmark or evidence that a policy
is superior. Use the paper's held-out results for comparisons.

Verified default output: **16 generated, 12 completed, 4 unfinished tasks;
13 movement delays, 54 blocked-entry attempts and zero committed collisions.**
Repeated state/event records match after excluding timing fields, and the
execution counters match the official episode runner on all 60 ticks.
The exported PNG was visually inspected; the HTML contains all 60 frames and
text playback controls without external stylesheets. Browser automation blocked
opening local HTML, so playback still needs the laptop check below.

## Rehearse and keep evidence

1. Run the command offline on the actual laptop and open the HTML in the browser
   that will be used. Check that playback and the frame controls work at the
   projector's resolution; use browser zoom if needed.
2. Spend about one minute: Adithya explains a belief update, Soham explains the
   assignment, and Minseong explains executed movement and replanning.
3. Pause at a useful frame and answer why some robots wait, why belief differs
   from a report, and why unfinished work remains at tick 60.
4. Keep the generated files locally. `trace.json` records the full configuration,
   seed, Git revision/dirty flag, script/model hashes and per-tick evidence.
   Timing fields can differ across runs; state and event records should repeat.
5. If the live command fails, name the failure and open the saved replay. Do not
   describe the fallback as a new execution.

For a quick nonvisual health check of the official integrated experiment CLI:

```bash
uv run --offline --no-sync python -m mapf_warehouse.experiments e9 --smoke \
  --output tmp/presentation-e9-smoke
```

The smoke has only six ticks and is not the visual presentation demo. Use a new
output directory for each smoke run, or the CLI's explicit resume option.
