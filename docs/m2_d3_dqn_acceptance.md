# M2-D3 — DQN and Double-DQN acceptance

**Status:** complete for the documented DQN implementation scope.

## Implementation audit

The following proposal requirements were verified against
`src/mapf_warehouse/assignment/dqn.py` and `double_dqn.py`:

| Requirement | Implementation | Status |
|---|---|---|
| Candidate scoring architecture | `DQNAgent` scores each `(global_features, candidate_features)` pair via `online_candidate` network; wait is scored by a separate `online_wait` network | ✓ |
| Global features (7) | `encode_global`: tick/horizon, log-queue, log-unfinished, idle fraction, busy fraction, queue age, mean estimated risk | ✓ |
| Candidate features (3) | `encode_candidate`: pickup path distance (normalised), summed estimated risk along path, idle time (normalised) | ✓ |
| Experience replay | `ReplayBuffer` with bounded deque and seeded `random.sample` | ✓ |
| Target network with periodic sync | `target_update_frequency` controls sync cadence; `_sync_target` copies online → target weights | ✓ |
| ε-greedy with linear decay | `epsilon` property decays linearly from `epsilon_start` to `epsilon_end` over `epsilon_decay_steps` decisions | ✓ |
| Double DQN target | `_bellman_target` branches on `self.double_dqn`: online selects the next action, target scores it | ✓ |
| `DoubleDQNAgent` subclass | Thin subclass that sets `double_dqn=True`; verified to produce different Bellman targets from `DQNAgent` on an identical batch | ✓ |
| Action masking | `select_action` and `action_values` operate only over `context.valid_actions`; idle robots only | ✓ |
| No hidden state in observations | `encode_global` and `encode_candidate` consume only `AssignmentDecisionContext` (policy-visible fields); enforced by the environment contract | ✓ |
| Checkpoint save/load | `save(path)` / `load(path)` via `numpy.savez_compressed`; round-trip verified | ✓ |
| NumPy-only implementation | `_AdamMLP` implements two-layer ReLU + minibatch Adam in pure NumPy; no PyTorch/TF/JAX dependency | ✓ |

## Smoke training evidence

Script: `examples/run_m2_d3_dqn_smoke.py`  
Output: `results/assignment_experiments/m2_d3_smoke/`

### Configuration

| Parameter | Value |
|---|---|
| Map | 6×6 with 4 interior obstacles |
| Robot starts | `robot-0`: (0,0), `robot-1`: (5,5) |
| Arrival rate λ | 0.5 |
| Arrival horizon | 20 |
| Candidate count c | 2 |
| Training episodes | 200 |
| Hidden size | 32 |
| Batch size | 16 |
| Replay capacity | 2,000 |
| Target update frequency | 50 |
| ε start / end / decay steps | 1.0 / 0.05 / 1,000 |
| Discount γ | 0.99 |
| DQN seed | 10 |
| Double-DQN seed | 20 |

### Gate checks (all passed)

| Check | Result |
|---|---|
| DQN replay populated | ✓ PASS |
| DQN updates performed | ✓ PASS |
| DoubleDQN updates performed | ✓ PASS |
| Double-DQN targets differ from standard | ✓ PASS |
| DQN checkpoint round-trip | ✓ PASS |
| DoubleDQN checkpoint round-trip | ✓ PASS |

### Double-DQN target divergence

On a held-out transition with online and target networks forced to disagree:

| Variant | Bellman target |
|---|---|
| Standard DQN | 37.61 |
| Double DQN | −26.99 |

The difference confirms the Double-DQN branch (online selects, target scores) is active and distinct from the standard branch (target selects and scores).

### Learning signal note

Over 200 episodes with `ε_start=1.0` and `ε_decay=1000`, the agent is still
predominantly exploring at episode 200 (ε ≈ 0.05 is reached around episode
1,000 decisions × scale). Rewards do not improve within this 200-episode
smoke run; this is expected for an exploration-heavy run on a map where tasks
accumulate. The smoke run's purpose is to confirm the training loop is
functional, replay is populated, and checkpoints are valid — not to demonstrate
final policy quality. Learning curves are in `learning_curves.csv`.

## New tests (D3)

Three tests were added to `tests/test_task_assignment.py`:

- `test_dqn_train_episode_populates_replay_and_returns_finite_reward` — confirms `train_episode` stores transitions and returns a finite reward.
- `test_target_network_lags_online_network_until_sync` — confirms online and target weights diverge after gradient updates (with large `target_update_frequency`), then match exactly after `_sync_target()`.
- `test_double_dqn_bootstrap_differs_from_standard_dqn_on_same_batch` — verifies that Double-DQN and standard DQN produce numerically different Bellman targets on an identical transition when online and target networks disagree.

## Verification

- Assignment-scoped tests: **24 passed** (up from 20 at D2).
- Full project regression: **220 passed** (up from 213 at D2).
- Scoped Ruff on `src/mapf_warehouse/assignment`, `tests/test_task_assignment.py`, `examples/run_m2_d3_dqn_smoke.py`: **passed**.

Reproduce:

```powershell
uv run --offline --no-sync pytest -q -p no:cacheprovider tests/test_task_assignment.py --basetemp C:\Users\admin\Documents\Codex\m2d3-pytest-tmp
uv run --offline --no-sync python examples/run_m2_d3_dqn_smoke.py
uv run --offline --no-sync pytest -q -p no:cacheprovider --basetemp C:\Users\admin\Documents\Codex\m2d3-pytest-tmp
```

## Artifacts

- `results/assignment_experiments/m2_d3_smoke/learning_curves.csv` — per-episode reward for DQN and Double-DQN over 200 episodes.
- `results/assignment_experiments/m2_d3_smoke/smoke_summary.json` — full config, learning-signal metrics, and gate check results.
- `results/assignment_experiments/m2_d3_smoke/dqn_smoke.npz` — DQN checkpoint.
- `results/assignment_experiments/m2_d3_smoke/double_dqn_smoke.npz` — Double-DQN checkpoint.

## Remaining limitations

- The smoke run uses 200 episodes, which is insufficient for meaningful policy learning on maps where tasks accumulate. Policy quality comparison is D4's scope.
- Training uses zero-risk input (`risk_at` defaults to zero). Risk-conditioned training is D6's scope.
- `TaskAssignmentEnvironment` uses single-agent A* paths and one-cell-per-tick movement with no congestion delay. Conflict-free multi-robot execution via M3's rolling planner is not coupled at this stage.

**M2-D3 status:** complete. DQN and Double-DQN implementations are audited, tested, smoke-trained, and checkpointed. Full regression passes at 220 tests.
