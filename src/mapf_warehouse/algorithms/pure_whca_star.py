"""Windowed Hierarchical Cooperative A* (WHCA*) for warehouse MAPF.

Design notes
------------
* Every agent searches with a *true* shortest-path heuristic (BFS distance map
  from its goal over the warehouse graph), not Manhattan distance, so shelves
  and aisles no longer mislead the planner into dead-end pockets.
* Space-time reservations live in hash tables, so a reservation lookup is O(1)
  instead of a scan over every other agent on every node expansion.
* An agent only "finishes" at its goal if it can actually stay there for the
  rest of the window.  Because of that check no blanket goal reservation is
  needed, so goal cells no longer act as walls for everybody else.
* Agents parked on their goals are not permanent obstacles.  Escalation level 0
  treats them as static obstacles (cheap); higher levels plan them last with a
  "dodge and return" search so they can step aside for others.
* Priorities are driven by progress (stalled agents first, then the agents
  farthest from their goals), with seeded random permutations as alternatives.
* A deadlock is handled by an escalation ladder (random orders, yielding
  parked agents, 2x and 4x windows, randomised tie-breaking) driven by a
  progress watchdog on the total true distance to goals.  ``None`` is returned
  only after the whole ladder has failed to improve for a long time.
"""

import heapq
import json
import math
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.models import Agent, Position, Warehouse

# Escalation level -> window multiplier. Level 0 keeps parked agents fixed;
# levels 1+ let some or all of them yield.
_LEVEL_WINDOW_MULTIPLIER = (1, 1, 2, 4)
_MAX_LEVEL = len(_LEVEL_WINDOW_MULTIPLIER) - 1
# Windows without a new best total distance before moving up one level.
_STALL_PATIENCE = 2
# Windows without a new best total distance before giving up completely.
_MAX_STALL = 40
# Extra random priority orders tried per level when the heuristic one fails.
_RANDOM_ORDERS = 6
_SEED = 0
# Goal-entry ordering is enforced up to this escalation level and dropped at
# the last level as a final resort.
_ENFORCE_ORDER_MAX_LEVEL = 2


@dataclass(frozen=True)
class WhcaOptions:
    """Toggle individual Pure WHCA* mechanisms for controlled ablations."""

    goal_entry_ordering: bool = True
    partial_yielding: bool = True
    strict_progress_acceptance: bool = True
    idle_tail_trimming: bool = True
    random_priority_orders: bool = True
    window_escalation: bool = True


def pure_whca_star(
    warehouse: Warehouse,
    agents: list[Agent],
    window_size: int = 5,
    *,
    stats: dict[str, object] | None = None,
    options: WhcaOptions | None = None,
    risk_at: Callable[[Position], float] | None = None,
    risk_weight: float = 1.0,
) -> dict[str, list[Position]] | None:
    """Plan paths using WHCA* only, without invoking CBS.

    Agents are planned one at a time inside a rolling window, reserving the
    space-time paths of agents planned earlier in that window. If a window
    cannot be planned, or total progress stalls, the planner escalates:
    alternative priority orders, parked agents that yield, larger windows and
    randomised tie-breaking. Returns conflict-free complete paths (all of equal
    length, every agent resting on its goal at the end), or ``None`` if the
    instance appears infeasible or the planner cannot make progress.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and non-negative")
    if not agents:
        return {}

    for agent in agents:
        agent.validate(warehouse)

    agent_ids = [agent.agent_id for agent in agents]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("Agent IDs must be unique.")

    if len({agent.start for agent in agents}) != len(agents):
        return None
    if len({agent.goal for agent in agents}) != len(agents):
        print("Pure WHCA*: two agents share the same goal; infeasible.")
        return None

    planner = _WindowedPlanner(
        warehouse,
        list(agents),
        window_size,
        options or WhcaOptions(),
        stats,
        risk_at,
        risk_weight,
    )
    for agent in agents:
        if agent.start not in planner.dist[agent.agent_id]:
            print(
                f"Pure WHCA*: goal of agent {agent.agent_id} is unreachable "
                "from its start."
            )
            return None

    return planner.run()


class _Reservations:
    """Space-time reservation table for one planning window."""

    __slots__ = ("edges", "vertex")

    def __init__(self) -> None:
        self.vertex: set[tuple[Position, int]] = set()
        # (from, to, t): an agent moves from -> to during t -> t + 1.
        self.edges: set[tuple[Position, Position, int]] = set()

    def add(self, path: list[Position]) -> None:
        for t, pos in enumerate(path):
            self.vertex.add((pos, t))
            if t:
                self.edges.add((path[t - 1], pos, t - 1))

    def move_ok(self, cur: Position, nxt: Position, t: int) -> bool:
        # Vertex conflict at t + 1, or a head-on swap during t -> t + 1.
        return (nxt, t + 1) not in self.vertex and (
            nxt,
            cur,
            t,
        ) not in self.edges

    def can_stay(self, pos: Position, t: int, horizon: int) -> bool:
        """True if ``pos`` is free from time ``t + 1`` to the window end."""
        vertex = self.vertex
        return all((pos, k) not in vertex for k in range(t + 1, horizon + 1))


class _WindowedPlanner:
    def __init__(
        self,
        warehouse: Warehouse,
        agents: list[Agent],
        window_size: int,
        options: WhcaOptions,
        stats: dict[str, object] | None,
        risk_at: Callable[[Position], float] | None = None,
        risk_weight: float = 1.0,
    ) -> None:
        self.warehouse = warehouse
        self.agents = agents
        self.window_size = window_size
        self.options = options
        self.stats = stats
        self.risk_at = risk_at
        self.risk_weight = risk_weight
        self.rng = random.Random(_SEED)
        self.windows_used = 0
        self.highest_escalation_level = 0
        self.stalled_windows = 0
        self.failure_reason = ""
        self.dist: dict[str, dict[Position, int]] = {
            agent.agent_id: _distance_map(warehouse, agent.goal)
            for agent in agents
        }
        self.goal_cells = {agent.goal for agent in agents}
        self.positions: dict[str, Position] = {
            agent.agent_id: agent.start for agent in agents
        }
        self.stall_count: dict[str, int] = {
            agent.agent_id: 0 for agent in agents
        }
        self._moves: dict[Position, tuple[Position, ...]] = {}
        self._goal_of: dict[str, Position] = {
            agent.agent_id: agent.goal for agent in agents
        }
        self._enforce_order = True
        self._distance_cache: dict[Position, dict[Position, int]] = {}
        self._cutoff_cache: dict[
            tuple[str, Position], frozenset[Position]
        ] = {}
        self.deps = self._goal_entry_dependencies()
        if not self.options.goal_entry_ordering:
            self.deps = {agent.agent_id: set() for agent in agents}

    # ------------------------------------------------- goal-entry ordering
    def _reaches(
        self, start: Position, goal: Position, blocked: Position
    ) -> bool:
        """True if ``goal`` is reachable from ``start`` without ``blocked``."""
        if start == goal:
            return True
        seen = {start}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in self.warehouse.get_neighbors(current):
                if neighbor == blocked or neighbor in seen:
                    continue
                if neighbor == goal:
                    return True
                seen.add(neighbor)
                queue.append(neighbor)
        return False

    def _goal_entry_dependencies(self) -> dict[str, set[str]]:
        """Map agent b -> agents that must finish before b may park.

        If b's goal cell separates agent a's start from a's goal (a must walk
        through that cell, e.g. b's goal is in the mouth of a dead-end aisle),
        b parking early seals a out forever. A cell can only separate if it
        lies on a shortest path, which is checked cheaply first. Cyclic
        dependencies cannot be honoured and are dropped.
        """
        far = 1 << 30
        deps: dict[str, set[str]] = {a.agent_id: set() for a in self.agents}
        for a in self.agents:
            dist_a = self.dist[a.agent_id]
            from_start = _distance_map(self.warehouse, a.start)
            total = dist_a[a.start]
            for b in self.agents:
                cell = b.goal
                if b is a or cell == a.start:
                    continue
                if from_start.get(cell, far) + dist_a.get(cell, far) != total:
                    continue
                if not self._reaches(a.start, a.goal, cell):
                    deps[b.agent_id].add(a.agent_id)

        # Peel agents with no unmet dependencies; whatever remains is cyclic.
        remaining = set(deps)
        while remaining:
            free = {i for i in remaining if not (deps[i] & remaining)}
            if not free:
                for i in remaining:
                    deps[i].clear()
                break
            remaining -= free
        return deps

    def _may_park(self, agent: Agent) -> bool:
        """False while agents routed through this goal are unfinished."""
        if not self._enforce_order:
            return True
        return all(
            self.positions[d] == self._goal_of[d]
            for d in self.deps[agent.agent_id]
        )

    def _cutoff_cells(self, agent_id: str) -> frozenset[Position]:
        """Cells whose occupation would cut ``agent_id`` off from its goal."""
        position = self.positions[agent_id]
        key = (agent_id, position)
        cached = self._cutoff_cache.get(key)
        if cached is not None:
            return cached
        far = 1 << 30
        goal = self._goal_of[agent_id]
        dist = self.dist[agent_id]
        total = dist[position]
        cutoff = frozenset(
            cell
            for cell, distance in _distance_map(
                self.warehouse, position
            ).items()
            if cell != position
            and cell != goal
            and distance + dist.get(cell, far) == total
            and not self._reaches(position, goal, cell)
        )
        self._cutoff_cache[key] = cutoff
        return cutoff

    def _keep_clear(self, agent_id: str) -> set[Position]:
        """Cells ``agent_id`` must not wait on while it holds others up."""
        blocked: set[Position] = set()
        for other_id in self.deps[agent_id]:
            if self.positions[other_id] != self._goal_of[other_id]:
                blocked |= self._cutoff_cells(other_id)
        return blocked

    def _waiting_spot(
        self, agent: Agent, keep_clear: set[Position]
    ) -> Position | None:
        """Best cell to wait on while ``agent`` may not park on its goal yet.

        The reachable cell closest (by true distance) to the goal that is not
        the goal itself, does not cut off anyone, and is not another agent's
        goal. Planning straight to it avoids wandering into the aisle that the
        waiting agent is holding up.
        """
        dist = self.dist[agent.agent_id]
        reachable = _distance_map(
            self.warehouse, self.positions[agent.agent_id]
        )
        best: tuple[tuple[int, int, int], Position] | None = None
        for cell, steps in reachable.items():
            if cell == agent.goal or cell in keep_clear:
                continue
            key = (int(cell in self.goal_cells), dist[cell], steps)
            if best is None or key < best[0]:
                best = (key, cell)
        return None if best is None else best[1]

    def _distance_to(self, target: Position) -> dict[Position, int]:
        cached = self._distance_cache.get(target)
        if cached is None:
            cached = _distance_map(self.warehouse, target)
            self._distance_cache[target] = cached
        return cached

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, list[Position]] | None:
        agents = self.agents
        positions = self.positions
        warehouse = self.warehouse
        paths: dict[str, list[Position]] = {
            agent.agent_id: [agent.start] for agent in agents
        }

        if self._all_done():
            return paths

        best_potential = self._potential()
        stall = 0
        max_windows = warehouse.rows * warehouse.cols * len(agents) * 10

        for window_index in range(1, max_windows + 1):
            self.windows_used = window_index
            level = min(stall // _STALL_PATIENCE, _MAX_LEVEL)
            if not self.options.window_escalation:
                level = 0
            self.highest_escalation_level = max(
                self.highest_escalation_level, level
            )
            planned = self._plan_window(level)
            if planned is None:
                self.failure_reason = "exhausted escalation ladder"
                print(
                    "Pure WHCA*: every escalation level failed in window "
                    f"{window_index}. Current positions: {positions}"
                )
                self._write_stats()
                return None
            window_paths = (
                self._trim_idle_tail(planned)
                if self.options.idle_tail_trimming
                else planned
            )

            # Commit only after a complete window has been planned.
            old_distance = {
                agent.agent_id: self.dist[agent.agent_id][
                    positions[agent.agent_id]
                ]
                for agent in agents
            }
            for agent in agents:
                agent_id = agent.agent_id
                segment = window_paths[agent_id]
                paths[agent_id].extend(segment[1:])
                positions[agent_id] = segment[-1]
                new_distance = self.dist[agent_id][segment[-1]]
                if new_distance == 0:
                    self.stall_count[agent_id] = 0
                elif new_distance >= old_distance[agent_id]:
                    self.stall_count[agent_id] += 1
                else:
                    self.stall_count[agent_id] = 0

            if self._all_done():
                break

            potential = self._potential()
            if potential < best_potential:
                best_potential = potential
                stall = 0
            else:
                stall += 1
                self.stalled_windows += 1
                if stall > _MAX_STALL:
                    self.failure_reason = "no-progress watchdog"
                    print(
                        "Pure WHCA*: no progress for "
                        f"{_MAX_STALL} windows (window {window_index}). "
                        f"Current positions: {positions}"
                    )
                    self._write_stats()
                    return None
        else:
            self.failure_reason = "max windows"
            print(
                "Pure WHCA*: maximum number of windows reached. "
                f"Current positions: {positions}"
            )
            self._write_stats()
            return None

        paths = self._trim(paths) if self.options.idle_tail_trimming else paths

        # Verify the complete paths, including window boundaries.
        conflicts = detect_conflicts(paths)
        if conflicts:
            self.failure_reason = "final conflict"
            print(f"Pure WHCA*: final path conflict detected: {conflicts}")
            self._write_stats()
            return None
        self._write_stats()
        return paths

    def _write_stats(self) -> None:
        if self.stats is not None:
            self.stats.update(
                {
                    "windows_used": self.windows_used,
                    "highest_escalation_level": (
                        self.highest_escalation_level
                    ),
                    "stalled_windows": self.stalled_windows,
                    "failure_reason": self.failure_reason or "success",
                    "final_positions": json.dumps(self.positions),
                }
            )

    # ----------------------------------------------------- window planning
    def _plan_window(
        self, start_level: int
    ) -> dict[str, list[Position]] | None:
        """Plan one window, escalating from ``start_level`` upwards.

        Level 0 keeps every parked agent fixed. At higher levels parked agents
        may yield: first all of them, then random subsets (a robot boxed in by
        several parked robots usually needs only one of them to step aside,
        while the others must stay put to keep a one-wide aisle usable).
        Above level 0 a plan is only accepted if it strictly reduces the total
        true distance to goals. This prevents two robots from endlessly
        trading places when the one that yields cannot get back. The least
        harmful plan found is kept as a last resort.
        """
        positions = self.positions
        movers = [a for a in self.agents if positions[a.agent_id] != a.goal]
        parked = [a for a in self.agents if positions[a.agent_id] == a.goal]
        fallback: dict[str, list[Position]] | None = None
        fallback_delta = 0

        max_level = (
            _MAX_LEVEL if self.options.window_escalation else 0
        )
        for level in range(start_level, max_level + 1):
            self.highest_escalation_level = max(
                self.highest_escalation_level, level
            )
            self._enforce_order = (
                self.options.goal_entry_ordering
                and level <= _ENFORCE_ORDER_MAX_LEVEL
            )
            horizon = self.window_size * _LEVEL_WINDOW_MULTIPLIER[level]
            tried: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

            attempts = (
                1 + _RANDOM_ORDERS
                if self.options.random_priority_orders
                else 1
            )
            for attempt in range(attempts):
                mover_order = self._order(movers, attempt)
                if level == 0:
                    fixed, yielding = parked, []
                elif attempt == 0:
                    fixed, yielding = [], list(parked)
                elif self.options.partial_yielding:
                    chance = 0.25 * ((attempt - 1) % 3 + 1)
                    yielding = [
                        a for a in parked if self.rng.random() < chance
                    ]
                    fixed = [a for a in parked if a not in yielding]
                    self.rng.shuffle(yielding)
                else:
                    fixed, yielding = [], list(parked)

                sequence = mover_order + yielding
                signature = (
                    tuple(a.agent_id for a in sequence),
                    tuple(a.agent_id for a in fixed),
                )
                if signature in tried:
                    continue
                tried.add(signature)

                randomize = attempt > 0 or level >= 2
                window_paths = self._try_order(
                    sequence, fixed, horizon, randomize
                )
                if window_paths is None:
                    continue
                delta = self._potential_change(window_paths)
                if level == 0:
                    # An all-idle window would only add waiting time; escalate
                    # inside the same window instead of committing it.
                    if not movers or any(
                        window_paths[a.agent_id][-1] != positions[a.agent_id]
                        for a in movers
                    ):
                        return window_paths
                elif (
                    delta < 0 or not self.options.strict_progress_acceptance
                ):
                    return window_paths
                if fallback is None or delta < fallback_delta:
                    fallback, fallback_delta = window_paths, delta
        return fallback

    @staticmethod
    def _trim_idle_tail(
        window_paths: dict[str, list[Position]],
    ) -> dict[str, list[Position]]:
        """Drop trailing timesteps in which no agent moves.

        Everybody is stationary after the last move, so the final state is
        unchanged, but robots that were blocked get to replan sooner instead
        of waiting out the rest of the window.
        """
        last_move = 0
        for segment in window_paths.values():
            for t in range(len(segment) - 1, 0, -1):
                if segment[t] != segment[t - 1]:
                    last_move = max(last_move, t)
                    break
        if last_move == 0:
            return window_paths
        return {
            agent_id: segment[: last_move + 1]
            for agent_id, segment in window_paths.items()
        }

    def _potential_change(
        self, window_paths: dict[str, list[Position]]
    ) -> int:
        """Change in total true distance to goals if the window commits."""
        return sum(
            self.dist[a.agent_id][window_paths[a.agent_id][-1]]
            - self.dist[a.agent_id][self.positions[a.agent_id]]
            for a in self.agents
        )

    def _order(self, movers: list[Agent], attempt: int) -> list[Agent]:
        """Heuristic order on attempt 0, seeded random permutations after."""
        if attempt == 0:
            index = {a.agent_id: i for i, a in enumerate(self.agents)}
            return sorted(
                movers,
                key=lambda a: (
                    -self.stall_count[a.agent_id],
                    -self.dist[a.agent_id][self.positions[a.agent_id]],
                    index[a.agent_id],
                ),
            )
        shuffled = list(movers)
        self.rng.shuffle(shuffled)
        return shuffled

    def _try_order(
        self,
        sequence: list[Agent],
        static_parked: list[Agent],
        horizon: int,
        randomize: bool,
    ) -> dict[str, list[Position]] | None:
        reservations = _Reservations()
        paths: dict[str, list[Position]] = {}

        # Level 0: agents resting on their goals are fixed obstacles.
        for agent in static_parked:
            stay = [self.positions[agent.agent_id]] * (horizon + 1)
            paths[agent.agent_id] = stay
            reservations.add(stay)

        for agent in sequence:
            segment = self._search(agent, reservations, horizon, randomize)
            if segment is None:
                return None
            paths[agent.agent_id] = segment
            reservations.add(segment)
        return paths

    # -------------------------------------------------------- space-time A*
    def _search(
        self,
        agent: Agent,
        reservations: _Reservations,
        horizon: int,
        randomize: bool,
    ) -> list[Position] | None:
        """Space-time A* for one agent inside one window.

        Returns a path of exactly ``horizon + 1`` positions. The search ends
        early at the goal only if the agent can stay there for the remainder
        of the window; otherwise it returns the reachable boundary state
        closest to the goal by true distance.
        """
        agent_id = agent.agent_id
        goal = agent.goal
        dist = self.dist[agent_id]
        start = self.positions[agent_id]
        may_park = self._may_park(agent)

        # An agent that must not park yet plans to an explicit waiting spot.
        keep_clear: set[Position] = set()
        target = goal
        if not may_park:
            keep_clear = self._keep_clear(agent_id)
            spot = self._waiting_spot(agent, keep_clear)
            if spot is not None:
                target = spot
                dist = self._distance_to(spot)
        can_finish = may_park or target != goal

        if self.risk_at is not None:
            return self._search_risk_aware(
                agent=agent,
                reservations=reservations,
                horizon=horizon,
                randomize=randomize,
                target=target,
                dist=dist,
                goal=goal,
                may_park=may_park,
                keep_clear=keep_clear,
                can_finish=can_finish,
            )

        start_state = (start, 0)
        came_from: dict[tuple[Position, int], tuple[Position, int] | None] = {
            start_state: None
        }
        counter = 0
        frontier: list[tuple[int, int, int, Position, int]] = [
            (dist[start], dist[start], counter, start, 0)
        ]

        while frontier:
            _, _, _, current, t = heapq.heappop(frontier)

            if (
                current == target
                and can_finish
                and reservations.can_stay(current, t, horizon)
            ):
                return _pad(
                    _reconstruct_path(came_from, (current, t)), horizon
                )
            if t >= horizon:
                continue

            for neighbor in self._moves_from(current):
                if not reservations.move_ok(current, neighbor, t):
                    continue
                next_state = (neighbor, t + 1)
                if next_state in came_from:
                    continue
                remaining = dist.get(neighbor)
                if remaining is None:
                    continue
                came_from[next_state] = (current, t)
                counter += 1
                heapq.heappush(
                    frontier,
                    (t + 1 + remaining, remaining, counter, neighbor, t + 1),
                )

        # The goal cannot be held inside this window: take the boundary state
        # with the smallest true distance, avoiding other agents' goal cells
        # and preferring cells with more exits (not dead ends).
        candidates = [s for s in came_from if s[1] == horizon]
        if not candidates:
            return None

        def score(i: int) -> tuple[int, int, int, int, int, float]:
            pos = candidates[i][0]
            on_own_goal = int(pos == goal and not may_park)
            blocks_others = int(pos in keep_clear)
            on_foreign_goal = int(pos in self.goal_cells and pos != target)
            exits = len(self._moves_from(pos)) - 1
            noise = self.rng.random() if randomize else float(i)
            return (
                on_own_goal,
                blocks_others,
                dist[pos],
                on_foreign_goal,
                -exits,
                noise,
            )

        best = min(range(len(candidates)), key=score)
        return _reconstruct_path(came_from, candidates[best])

    def _search_risk_aware(
        self,
        agent: Agent,
        reservations: _Reservations,
        horizon: int,
        randomize: bool,
        target: Position,
        dist: dict[Position, int],
        goal: Position,
        may_park: bool,
        keep_clear: set[Position],
        can_finish: bool,
    ) -> list[Position] | None:
        """Search a window by movement cost plus destination-cell risk.

        The start cell is excluded from cost. Every transition, including a
        wait, costs ``1 + risk_weight * risk_at(destination)``. The true
        distance map remains an admissible heuristic because each transition
        costs at least one. Reservations are checked exactly as in standard
        WHCA*.
        """
        assert self.risk_at is not None
        start = self.positions[agent.agent_id]
        start_state = (start, 0)
        came_from: dict[
            tuple[Position, int], tuple[Position, int] | None
        ] = {start_state: None}
        best_cost: dict[tuple[Position, int], float] = {start_state: 0.0}
        counter = 0
        frontier: list[tuple[float, int, int, Position, int, float]] = [
            (float(dist[start]), dist[start], counter, start, 0, 0.0)
        ]

        while frontier:
            _, _, _, current, t, cost = heapq.heappop(frontier)
            state = (current, t)
            if cost > best_cost.get(state, float("inf")):
                continue

            if (
                current == target
                and can_finish
                and reservations.can_stay(current, t, horizon)
            ):
                return _pad(_reconstruct_path(came_from, state), horizon)
            if t >= horizon:
                continue

            for neighbor in self._moves_from(current):
                if not reservations.move_ok(current, neighbor, t):
                    continue
                remaining = dist.get(neighbor)
                if remaining is None:
                    continue

                risk = self.risk_at(neighbor)
                if not 0.0 <= risk <= 1.0:
                    raise ValueError("Risk values must be between 0 and 1")
                next_state = (neighbor, t + 1)
                next_cost = cost + 1.0 + self.risk_weight * risk
                if next_cost >= best_cost.get(next_state, float("inf")):
                    continue

                best_cost[next_state] = next_cost
                came_from[next_state] = state
                counter += 1
                heapq.heappush(
                    frontier,
                    (
                        next_cost + remaining,
                        remaining,
                        counter,
                        neighbor,
                        t + 1,
                        next_cost,
                    ),
                )

        candidates = [state for state in best_cost if state[1] == horizon]
        if not candidates:
            return None

        candidate_order = {
            state: index for index, state in enumerate(candidates)
        }

        def score(
            state: tuple[Position, int],
        ) -> tuple[int, int, int, int, float, int, float]:
            pos = state[0]
            on_own_goal = int(pos == goal and not may_park)
            blocks_others = int(pos in keep_clear)
            on_foreign_goal = int(pos in self.goal_cells and pos != target)
            exits = len(self._moves_from(pos)) - 1
            noise = (
                self.rng.random()
                if randomize
                else float(candidate_order[state])
            )
            # Keep progress/safe stopping criteria first; use cumulative risk
            # cost to break ties between equally promising boundary states.
            return (
                on_own_goal,
                blocks_others,
                dist[pos],
                on_foreign_goal,
                best_cost[state],
                -exits,
                noise,
            )

        best = min(candidates, key=score)
        return _reconstruct_path(came_from, best)

    def _moves_from(self, pos: Position) -> tuple[Position, ...]:
        moves = self._moves.get(pos)
        if moves is None:
            moves = (pos, *self.warehouse.get_neighbors(pos))
            self._moves[pos] = moves
        return moves

    # --------------------------------------------------------------- misc
    def _all_done(self) -> bool:
        return all(self.positions[a.agent_id] == a.goal for a in self.agents)

    def _potential(self) -> int:
        return sum(
            self.dist[a.agent_id][self.positions[a.agent_id]]
            for a in self.agents
        )

    def _trim(
        self, paths: dict[str, list[Position]]
    ) -> dict[str, list[Position]]:
        """Drop trailing steps where every agent already rests on its goal."""
        last_busy = 0
        for agent in self.agents:
            path = paths[agent.agent_id]
            for index in range(len(path) - 1, -1, -1):
                if path[index] != agent.goal:
                    last_busy = max(last_busy, index + 1)
                    break
        return {
            agent_id: path[: last_busy + 1] for agent_id, path in paths.items()
        }


def _distance_map(warehouse: Warehouse, goal: Position) -> dict[Position, int]:
    """BFS true distance from every reachable cell to ``goal``."""
    distance = {goal: 0}
    queue = deque([goal])
    while queue:
        current = queue.popleft()
        for neighbor in warehouse.get_neighbors(current):
            if neighbor not in distance:
                distance[neighbor] = distance[current] + 1
                queue.append(neighbor)
    return distance


def _pad(path: list[Position], horizon: int) -> list[Position]:
    if len(path) < horizon + 1:
        path.extend([path[-1]] * (horizon + 1 - len(path)))
    return path


def _reconstruct_path(
    came_from: dict[tuple[Position, int], tuple[Position, int] | None],
    state: tuple[Position, int],
) -> list[Position]:
    """Reconstruct a position-only path from a time-expanded search state."""
    path: list[Position] = []
    current_state: tuple[Position, int] | None = state
    while current_state is not None:
        position, _ = current_state
        path.append(position)
        current_state = came_from[current_state]
    path.reverse()
    return path
