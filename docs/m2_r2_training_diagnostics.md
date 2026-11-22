> **Historical gate note:** The initial R2 results and gate recommendation below predate the corrected reward audit. Later sections record the operative per-transition backlog reward `-unfinished_count`, with sojourn time measured separately. Use corrected-reward D4-D7 reports and artifacts for current evaluation status; retain earlier R2 metrics only as historical diagnostics.

# M2-R2 — Direct-map training diagnostics

**Status:** evaluation gate unresolved; do not scale the training sweep yet.

## Implemented for this drop

- Added optional training-only potential shaping to `DQNAgent.train_episode`. The replay reward is `r + gamma * Phi(s') - Phi(s)`; terminal next potential is zero. The episode return and all evaluation rewards remain unshaped. The callback consumes only policy-visible `AssignmentDecisionContext` and is disabled by default.
- Added `examples/run_m2_r2_training.py` to run DQN/Double-DQN on the proposal maps with two decision-based epsilon schedules, with/without a queue-length potential, fixed training/evaluation seeds, and saved raw-reward curves, checkpoints, and evaluation summaries.
- Added tests for static-risk cache equivalence/refresh, dynamic risk recomputation, and discounted potential shaping including terminal handling.

## Runtime and bottleneck evidence

After the mean-risk cache, a ten-tick-horizon DQN episode with lambda 0.3 took 0.316 s on warehouse A and 0.527 s on warehouse B. A cProfile run on warehouse A attributed 0.514 s of 0.765 profiled seconds to 111 A* calls. Reusing candidate pickup paths within a decision reduced that count to 28 in the same 10-tick profile and reduced measured episode time to 0.190 s on warehouse A and 0.315 s on warehouse B. This is a useful reduction, but the proposed ~0.05 s full episode has not been achieved.

## Training evidence

A five-episode, one-evaluation-seed smoke run completed all eight warehouse-A combinations (DQN/Double-DQN × epsilon decay 2,000/20,000 decisions × no shaping/queue potential). All combinations produced the same evaluation outcome. This validates script execution and artifact writing only; it is not learning evidence.

A longer direct-map run used warehouse A, lambda 0.3, arrival horizon 30, four robots, candidate count 3, DQN, no shaping, epsilon decay 2,000, training seed 7000, 100 episodes, and evaluation seeds 8000–8009. It took **224.3 s**. Early/late 30-episode means of the original training reward were −5,246.7 and −4,995.9. All 10 held-out episodes hit the 300-step cap; mean reward was −2,528.8, mean assigned tasks 4.5, and mean completed tasks 4.3.

On those same 10 seeds, nearest-greedy hit the cap on 9/10 episodes and averaged −2,878.6 reward, 8.9 assigned tasks, and 6.3 completed tasks. The cap alone therefore did **not** establish DQN collapse: DQN assigned tasks on every seed. The trained policy had a descriptively higher reward but fewer completions, so this initial run did not establish policy superiority.

A follow-up used three training seeds (7000–7002), 100 episodes per seed, epsilon decay over 50,000 decisions, and the same 10 held-out evaluation seeds. DQN without shaping averaged −2,606.7 raw reward, 4.37 assigned, and 3.93 completed tasks; queue-potential-shaped DQN averaged −2,594.0 reward, 4.33 assigned, and 3.90 completed. Double DQN without shaping averaged −2,606.7 reward, 4.37 assigned, and 3.93 completed. Every trained-policy evaluation episode hit the 300-step cap (10/10). The matched nearest-greedy baseline was identical in these runs: −2,878.6 reward, 8.9 assigned, 6.3 completed, with 9/10 cap hits. These descriptive results show that reward alone favors the learned policies under the current metric, while the task throughput metrics favor nearest-greedy. Queue shaping did not improve completion, and these experiments do not support a claim that DQN or Double DQN learned a better assignment policy. Evaluation artifact CSVs retain the per-seed and per-run results.

## Gate decision

R2 remains **unresolved**. The multi-seed follow-up removes the single-training-seed limitation, but the fixed-window evaluation is truncated for every learned-policy episode and favors the learned policies on raw reward while nearest-greedy completes more work. This points to a mismatch between the reward/objective and throughput, or to weak learned assignment behavior; it does not isolate which cause dominates. The initial diagnosis that the earlier run demonstrated a degenerate wait policy was too strong: the learned agents assign tasks, but fewer than the greedy baseline. The tested potential-based shaping and extended epsilon schedule did not close that task-completion gap. For the project, use throughput as the primary operational outcome and retain proposal reward as the RL objective. Do not describe R2 as passed or scale to the full sweep until the reward's sojourn-time term and the learning gate are explicit.

Next, preserve the current outputs, confirm the intended meaning of the proposal's sojourn-time reward term, then use fixed-window evaluation to report throughput, reward, assignments, completions, remaining queue, cap hits, and measured service time separately. The current R2 run already provides a 300-step cap and actual step counts, but service-time measurement is missing. Any reward change should be a separately reviewed change with tests and a documented rationale. Do not tune shaping as if it can change the optimal policy: potential-based shaping is policy-invariant under its assumptions. Existing D0–D7 artifacts remain unchanged.

## Reward and metric audit

The assignment environment now rewards `-N_unfinished` once per active transition, where queued and in-service tasks are counted after the assignment action and before movement. New arrivals begin accruing on the following transition; a completing task incurs the final unit cost on its completion transition. This removes the separate completion-time charge and makes the cumulative backlog cost equal arrival-to-completion tick difference. The D0 reward contract was updated to match this timing.

The R2 evaluation CSV records each run's step count, tasks completed, tasks remaining, reward, and truncation flag. For a fixed-window comparison, report throughput as `tasks_completed / steps` (steps are simulated ticks here), alongside completed tasks and final unfinished count. The R2 runner does not currently calculate mean task service time per completed task. Under the revised reward, `-total_reward / tasks_completed` equals mean sojourn only when all tasks counted in reward have completed; on capped runs it also includes partial backlog age for unfinished tasks and is not a direct per-task measurement. Prefer aggregating the existing `sojourn_time` transition info for completed tasks.

The matched R2 runs and training curves recorded earlier in this document used the previous reward implementation; they are historical diagnostics and are not directly comparable with runs after this reward correction. The matched R2 runs use a 300-step cap, but an episode can terminate before the cap if the arrival stream ends and work drains. Compare throughput using the recorded actual step count, and retain cap-hit counts and remaining work so early termination and truncation remain visible.

## Verification

- Focused assignment tests after route-path reuse: **29 passed**.
- Full project regression after code changes: **225 passed in 2.38 s**.
- M2-scoped Ruff: **passed**.
- Experiment outputs: `results/assignment_experiments/m2_r2_direct_training/`.
