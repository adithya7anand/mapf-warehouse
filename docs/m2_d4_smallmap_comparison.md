# M2-D4 — Small-map policy comparison

**Status:** initial 300-episode results below are historical and superseded by
the corrected-reward, three-training-seed evaluation in
`results/assignment_experiments/m2_d4_multiseed_reward_fix/`.

## Corrected-reward rerun (authoritative)

The reward is now exactly `-unfinished_task_count` per transition. Completed
task sojourn time is measured separately and is not added a second time to the
reward. The corrected run used 100 training episodes for each of three seeds
(101, 202, 303) and ten shared evaluation seeds (3000–3009).

| Policy | Completed tasks | Mean service time | Throughput/tick | Truncated |
|---|---:|---:|---:|---:|
| nearest_greedy | 8.60 | 14.58 | 0.2044 | 0/30 |
| risk_aware_greedy | 8.60 | 14.58 | 0.2044 | 0/30 |
| tabular_q | 8.60 | 15.79 | 0.2011 | 0/30 |
| dqn | 8.60 | 21.25 | 0.1641 | 0/30 |
| double_dqn | 8.60 | 22.38 | 0.1558 | 0/30 |

The learned policies completed the same number of tasks but had lower
throughput and longer service times than nearest-greedy in this small-map run.
This is descriptive evidence, not a significance test or a convergence claim.
The corrected learning curves also do not show consistent improvement across
all three training seeds.

Artifacts: `learning_curves.csv`, `policy_comparison.csv`, and six checkpoints in
`results/assignment_experiments/m2_d4_multiseed_reward_fix/`.

The remaining sections describe the earlier reward implementation and should
be read only as historical context.

## Setup

Script: `examples/run_m2_d4_smallmap_comparison.py`  
Output: `results/assignment_experiments/m2_d4_smallmap/`

| Parameter | Value |
|---|---|
| Map | 6×6 with 4 interior obstacles |
| Robot starts | robot-0: (0,0), robot-1: (5,5) |
| Arrival rate λ | 0.5 |
| Arrival horizon | 20 ticks |
| Candidate count c | 2 |
| Training episodes | 300 |
| Evaluation seeds | 3000–3009 (10 matched seeds) |
| DQN / DoubleDQN hidden size | 32 |
| Batch size | 16 |
| Replay capacity | 4,000 |
| Target update frequency | 50 steps |
| ε start / end / decay steps | 1.0 / 0.05 / 2,000 |
| Discount γ | 0.99 |
| Risk input | zero (risk integration is D6) |

## Policy comparison (mean over 10 eval seeds)

| Policy | Mean reward | Mean completed | Mean approx. sojourn |
|---|---:|---:|---:|
| nearest_greedy | −280.40 | 8.60 | 29.16 |
| risk_aware_greedy | −280.40 | 8.60 | 29.16 |
| tabular_q | −305.20 | 8.60 | 31.72 |
| dqn | −60,970.80 | 2.50 | 25,821.09 |
| double_dqn | −787.80 | 8.60 | 70.93 |

`approx_mean_sojourn` is computed as `−total_reward / tasks_completed` and is an approximation because the reward mixes per-tick backlog cost with per-completion sojourn cost.

## Learning signal

| Learner | Early mean (ep 1–30) | Late mean (ep 271–300) | Improved |
|---|---:|---:|---|
| tabular_q | −408.73 | −469.47 | ✗ |
| dqn | −575.20 | −2,892.67 | ✗ |
| double_dqn | −533.73 | −1,146.73 | ✗ |

None of the three learners improved over 300 episodes. The causes are documented below.

## Findings and interpretation

**Greedy baselines** (nearest and risk-aware) perform identically because the environment uses zero risk input. Both complete 8.6 tasks on average with a mean sojourn of ~29 ticks. These are the baselines to beat.

**Standard DQN** collapsed — it learned to always select `WaitAction()` at eval time. This causes the episode to never drain, hitting the 10,000-step safety cap added to `evaluate_policy_episode`. The cap was added in this drop to handle exactly this case. The collapse is a known DQN training pathology: with `ε_start=1.0` and a 300-episode training budget, the wait action is selected nearly as often as assign during training, producing noisy Q-value estimates that make the greedy policy prefer waiting indefinitely.

**Double DQN** completed the same number of tasks as the greedy baselines but with higher sojourn time (70.93 vs 29.16), suggesting it assigns tasks but not optimally. It did not collapse because Double DQN's more conservative target estimates suppressed Q-value overestimation enough to avoid pure wait collapse.

**Tabular Q-learning** matched greedy completion count with slightly higher sojourn, consistent with D2 observations.

## Root cause of no improvement in 300 episodes

1. **Exploration / exploitation imbalance.** At 300 episodes × ~20 decisions/episode = ~6,000 decisions, `ε` is still well above `ε_end=0.05` for most of training (ε decays over 2,000 decisions, so it hits 0.05 around episode 100). After episode 100 the policy is mostly greedy on early noisy Q-values.
2. **Reward scale.** The negative reward grows large when tasks accumulate (−1 per unfinished task per tick), creating a very noisy signal that overwhelms the Q-value learning for a 32-unit network.
3. **Episode variance.** With λ=0.5 and horizon=20, Poisson arrivals create high-variance episodes. 300 episodes is insufficient to average this out for a neural network.

These findings inform D5: training on the proposal maps will use more episodes, and results will be reported with the explicit note that DQN requires substantially more training than this smoke-scale run.

## Infrastructure change

`evaluate_policy_episode` in `src/mapf_warehouse/assignment/baselines.py` was given a `max_steps=10_000` parameter to guard against policies that refuse to assign tasks. The default is large enough that well-behaved policies always terminate normally; only collapsed policies hit the cap.

## Verification

- Full project regression: **220 passed** (no new tests added for D4; `max_steps` change is backward-compatible).
- Scoped Ruff on `src/mapf_warehouse/assignment`, `tests/test_task_assignment.py`, `examples/run_m2_d4_smallmap_comparison.py`: **passed**.

Reproduce:

```powershell
uv run --offline --no-sync python examples/run_m2_d4_smallmap_comparison.py
```

## Artifacts

- `results/assignment_experiments/m2_d4_smallmap/learning_curves.csv`
- `results/assignment_experiments/m2_d4_smallmap/policy_comparison.csv`
- `results/assignment_experiments/m2_d4_smallmap/summary.json`
- `results/assignment_experiments/m2_d4_smallmap/dqn_smallmap.npz`
- `results/assignment_experiments/m2_d4_smallmap/double_dqn_smallmap.npz`

**M2-D4 status:** complete. Greedy baselines outperform learners at 300 episodes. DQN collapse documented and cap added. Double-DQN matches greedy completion at higher sojourn. All findings recorded; no claim is made that the learners are fully trained.
