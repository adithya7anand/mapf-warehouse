"""Semi-MDP training episodes: the v2 learners learn only at decision ticks.

A decision tick has two or more valid actions (at least one idle candidate
robot, plus Wait). Ticks where Wait is the only action are not decisions: the
simulator still runs them, and their rewards are folded into the transition of
the decision before them. Each stored transition therefore spans ``tau >= 1``
ticks and carries

    reward   = sum_{k < tau} gamma**k * r_{t+k}
    discount = gamma**tau

so the learning target is ``reward + discount * max_a' Q(s_{t+tau}, a')``
(Sutton, Precup and Singh 1999; Bradtke and Duff 1995).

Episode ends are handled separately:

- terminal (the environment reports ``done``: arrivals stopped and every task
  finished): the last transition has no successor and is not bootstrapped;
- truncated (the training tick cap cut the episode): the last transition is
  bootstrapped from the state where the episode was cut, because the task
  itself would have continued (Pardo et al. 2018, partial-episode bootstrapping).

Wait is event-driven (:class:`WaitHold`): after a learner chooses Wait, the
next decision epoch is the next event (a task arrives, a robot becomes free,
or the candidate set changes), or ``max_hold`` ticks later, as in event-driven
SMDP dispatching (Crites and Barto 1996). Otherwise a Wait would bootstrap
one tick later from an almost identical state, while an assignment
bootstraps only after the many forced-wait ticks that follow it; with noisy
estimates, that asymmetry makes Wait look better than it is.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

from mapf_warehouse.assignment.state import (
    AssignmentAction,
    AssignmentDecisionContext,
    WaitAction,
)

if TYPE_CHECKING:
    from mapf_warehouse.assignment.environment import TaskAssignmentEnvironment


@dataclass(frozen=True)
class SemiMDPTransition:
    """One decision-to-decision transition handed to a learner."""

    payload: Any
    reward: float
    discount: float
    ticks: int
    next_context: AssignmentDecisionContext | None
    terminal: bool
    truncated: bool


@dataclass
class _Pending:
    payload: Any
    reward: float = 0.0
    discount: float = 1.0
    ticks: int = 0

    def accrue(self, reward: float, gamma: float) -> None:
        self.reward += self.discount * reward
        self.discount *= gamma
        self.ticks += 1


def is_decision(context: AssignmentDecisionContext) -> bool:
    """Whether this tick offers a real decision (two or more valid actions)."""
    return len(context.valid_actions) > 1


class WaitHold:
    """Keeps a chosen Wait in force until the next event or ``max_hold`` ticks.

    The event signature is the oldest task, the queue length, the candidate
    robots and the busy robots; any arrival, completion or new candidate
    changes it. A tick number lower than the last one seen starts a new episode.
    """

    def __init__(self, max_hold: int) -> None:
        if max_hold < 1:
            raise ValueError("max_hold must be at least 1")
        self.max_hold = int(max_hold)
        self._signature: tuple | None = None
        self._expiry = -1
        self._last_tick: int | None = None

    @staticmethod
    def signature(context: AssignmentDecisionContext) -> tuple:
        observation = context.observation
        head = observation.pending_tasks[0].task_id if observation.pending_tasks else None
        return (head, len(observation.pending_tasks),
                tuple(candidate.robot_id for candidate in context.candidates),
                tuple(robot.robot_id for robot in observation.robots if not robot.idle))

    def active(self, context: AssignmentDecisionContext) -> bool:
        tick = context.observation.tick
        if self._last_tick is not None and tick < self._last_tick:
            self.clear()
        self._last_tick = tick
        return (self._signature is not None and tick < self._expiry
                and self.signature(context) == self._signature)

    def update(self, context: AssignmentDecisionContext, action: AssignmentAction) -> None:
        """Start a hold after a Wait that had alternatives; clear it otherwise."""
        if isinstance(action, WaitAction) and is_decision(context):
            self._signature = self.signature(context)
            self._expiry = context.observation.tick + self.max_hold
        else:
            self.clear()

    def clear(self) -> None:
        self._signature, self._expiry = None, -1


def run_semi_mdp_episode(
    environment: "TaskAssignmentEnvironment",
    *,
    choose: Callable[[AssignmentDecisionContext], tuple[AssignmentAction, Any]],
    store: Callable[[SemiMDPTransition], None],
    discount: float,
    reward_scale: float = 1.0,
    seed: int | None = None,
    max_steps: int = 300,
    hold: WaitHold | None = None,
) -> tuple[float, bool]:
    """Run one training episode; return (unscaled total reward, truncated).

    ``choose`` is called only at decision ticks and returns the action plus a
    learner-specific payload (for example the encoded state and action index).
    ``store`` receives every completed transition, in order. Rewards handed to
    ``store`` are multiplied by ``reward_scale``; the returned total is not.
    With ``hold``, ticks inside an active Wait hold are not decisions: Wait is
    repeated and its reward joins the pending transition.
    """
    if not 0.0 <= discount <= 1.0:
        raise ValueError("discount must be in [0, 1]")
    if not isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale must be finite and positive")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    environment.reset(seed=seed)
    context = environment.decision_context()
    pending: _Pending | None = None
    total = 0.0
    steps = 0
    if hold is not None:
        hold.clear()
    while not environment.done and steps < max_steps:
        if hold is not None and hold.active(context):
            action = WaitAction()
        elif is_decision(context):
            if pending is not None:
                store(SemiMDPTransition(pending.payload, pending.reward, pending.discount,
                                        pending.ticks, context, False, False))
            action, payload = choose(context)
            pending = _Pending(payload)
            if hold is not None:
                hold.update(context, action)
        else:
            action = context.valid_actions[0]
        transition = environment.step(action)
        if not isfinite(transition.reward):
            raise ValueError("environment reward must be finite")
        total += transition.reward
        steps += 1
        if pending is not None:
            pending.accrue(reward_scale * transition.reward, discount)
        context = environment.decision_context()
    truncated = not environment.done
    if pending is not None:
        store(SemiMDPTransition(pending.payload, pending.reward, pending.discount,
                                pending.ticks, context if truncated else None,
                                not truncated, truncated))
    return total, truncated


def monte_carlo_returns(
    episode: list[SemiMDPTransition],
    discount: float,
) -> list[tuple[SemiMDPTransition, float]]:
    """Discounted return from each decision of one episode, for value warm starts.

    ``G_i = reward_i + discount_i * G_{i+1}`` from the last transition back. A
    truncated episode has no observed tail, so decisions closer to the cut than
    ``3 / (1 - gamma)`` ticks (the tail would carry over 5% of the weight) are
    left out rather than given a return that ignores the rest of the task.
    With gamma=1 the missing tail never decays, so no truncated return is used.
    """
    if not 0 <= discount <= 1:
        raise ValueError("discount must be in [0, 1]")
    if not episode:
        return []
    if not episode[-1].terminal and discount == 1:
        return []
    remaining = [0] * len(episode)
    ticks = 0
    for index in range(len(episode) - 1, -1, -1):
        ticks += episode[index].ticks
        remaining[index] = ticks
    cutoff = 0 if episode[-1].terminal else 3.0 / (1.0 - discount)
    returns, value = [], 0.0
    for index in range(len(episode) - 1, -1, -1):
        value = episode[index].reward + episode[index].discount * value
        if remaining[index] >= cutoff:
            returns.append((episode[index], value))
    returns.reverse()
    return returns


__all__ = [
    "SemiMDPTransition",
    "WaitHold",
    "is_decision",
    "monte_carlo_returns",
    "run_semi_mdp_episode",
]
