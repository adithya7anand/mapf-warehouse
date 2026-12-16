"""Seeded task-assignment MDP with optional rolling MAPF execution.

This module owns task arrivals, queue/assignment state, action validity, and
episode reward. By default robots advance on independent shortest paths;
``rolling_planner`` enables conflict-free execution through Module 3 WHCA* or
ECBS. Policy-visible risk and planner risk can be supplied separately.
"""

import random
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite
from time import perf_counter

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.assignment.state import (
    AssignAction,
    AssignmentAction,
    AssignmentDecisionContext,
    AssignmentObservation,
    BusyRobotFeatures,
    CandidateFeatures,
    DecisionExtras,
    RobotSnapshot,
    WaitAction,
)
from mapf_warehouse.models import Agent, Position, Warehouse
from mapf_warehouse.simulation.deadlines import deadline
from mapf_warehouse.simulation.environment import SimulationEnvironment
from mapf_warehouse.simulation.progress import StallMonitor
from mapf_warehouse.simulation.random_seeds import derive_seed
from mapf_warehouse.simulation.task_generator import (
    PickupDeliveryTask,
    PoissonTaskGenerator,
)


@dataclass
class _Robot:
    robot_id: str
    position: Position
    idle_since: int
    task: PickupDeliveryTask | None = None
    route: list[Position] | None = None
    route_index: int = 0
    at_pickup: bool = False

    @property
    def idle(self) -> bool:
        return self.task is None


@dataclass(frozen=True)
class AssignmentStep:
    """Transition result returned by :meth:`TaskAssignmentEnvironment.step`."""

    observation: AssignmentObservation
    reward: float
    done: bool
    info: dict[str, object]


class TaskAssignmentEnvironment:
    """Task assignment environment implementing the M2-D1 transition contract.

    Each step applies an assignment/wait decision to the current FIFO queue,
    advances busy robots by one planned cell, increments time, and then samples
    arrivals for the new tick. Arrivals are available for assignment next step.
    Arrivals stop at ``arrival_horizon``; the episode drains until all tasks
    complete. Each transition rewards ``-N_unfinished`` after the assignment
    action and before movement. A task arriving at the end of a tick first
    incurs cost on the next transition; a completing task incurs its final
    unit cost on that transition.
    """

    def __init__(
        self,
        warehouse: Warehouse,
        robot_starts: Mapping[str, Position],
        *,
        arrival_rate: float,
        arrival_horizon: int,
        candidate_count: int,
        seed: int | None = None,
        risk_at: Callable[[Position], float] | None = None,
        planning_risk_at: Callable[[Position], float] | None = None,
        cache_static_risk_summary: bool = False,
        rolling_planner: str | None = None,
        rolling_window: int = 5,
        rolling_commit_steps: int = 1,
        ecbs_weight: float = 1.5,
        planning_timeout_seconds: float | None = None,
        ecbs_max_high_level_nodes: int | None = None,
        planning_risk_weight: float = 0.0,
        planning_risk_wait_penalty: float = 0.0,
        sense: Callable[[Mapping[str, Position]], object] | None = None,
        true_state_at: Callable[[Position], str] | None = None,
        congestion_delay_probability: float = 0.0,
        simulation: SimulationEnvironment | None = None,
        stall_threshold: int = 20,
        rich_context: bool = False,
    ) -> None:
        if arrival_horizon <= 0:
            raise ValueError("arrival_horizon must be positive")
        if candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        if rolling_planner not in {None, "whca_star", "ecbs", "ecbs_full_trip"}:
            raise ValueError(
                "rolling_planner must be None, 'whca_star', 'ecbs', or 'ecbs_full_trip'"
            )
        if rolling_window <= 0:
            raise ValueError("rolling_window must be positive")
        if (isinstance(rolling_commit_steps, bool)
                or not isinstance(rolling_commit_steps, int)
                or not 1 <= rolling_commit_steps <= rolling_window):
            raise ValueError("rolling_commit_steps must be an integer in 1..rolling_window")
        if not isfinite(ecbs_weight) or ecbs_weight < 1:
            raise ValueError("ecbs_weight must be finite and >= 1")
        if planning_timeout_seconds is not None and (
            not isfinite(planning_timeout_seconds) or planning_timeout_seconds <= 0
        ):
            raise ValueError("planning_timeout_seconds must be finite and positive")
        if ecbs_max_high_level_nodes is not None and ecbs_max_high_level_nodes < 1:
            raise ValueError("ecbs_max_high_level_nodes must be positive when set")
        if not isfinite(planning_risk_weight) or planning_risk_weight < 0:
            raise ValueError("planning_risk_weight must be finite and non-negative")
        if not isfinite(planning_risk_wait_penalty) or planning_risk_wait_penalty < 0:
            raise ValueError("planning_risk_wait_penalty must be finite and non-negative")
        if not 0.0 <= congestion_delay_probability <= 1.0:
            raise ValueError("congestion_delay_probability must be between 0 and 1")
        if not robot_starts:
            raise ValueError("at least one robot start is required")
        if len(set(robot_starts.values())) != len(robot_starts):
            raise ValueError("robot start positions must be unique")
        for robot_id, position in robot_starts.items():
            if not robot_id.strip():
                raise ValueError("robot IDs cannot be empty")
            if not warehouse.is_valid(position):
                raise ValueError(f"invalid start position for {robot_id}: {position}")

        self.warehouse = warehouse
        self._stall_monitor = StallMonitor(warehouse, stall_threshold)
        self.robot_starts = dict(sorted(robot_starts.items()))
        self.arrival_rate = arrival_rate
        self.arrival_horizon = arrival_horizon
        self.candidate_count = candidate_count
        self.rolling_planner = rolling_planner
        self.rolling_window = rolling_window
        self.rolling_commit_steps = rolling_commit_steps
        self.ecbs_weight = ecbs_weight
        self.planning_timeout_seconds = planning_timeout_seconds
        self.ecbs_max_high_level_nodes = ecbs_max_high_level_nodes
        self.planning_risk_weight = planning_risk_weight
        self.planning_risk_wait_penalty = planning_risk_wait_penalty
        if (
            planning_risk_weight > 0
            and risk_at is None
            and planning_risk_at is None
            and simulation is None
        ):
            raise ValueError("a risk callback is required when planning risk is weighted")
        if simulation is not None and simulation.warehouse is not warehouse:
            raise ValueError("simulation must use the same warehouse instance")
        if simulation is not None and (sense is not None or true_state_at is not None):
            raise ValueError("pass either simulation or explicit sensing/state callbacks")
        self.seed = seed
        self.simulation = simulation
        # v2 learners read DecisionExtras; building them costs static BFS
        # distances only and never touches hidden congestion or any RNG.
        self.rich_context = bool(rich_context)
        self._distance_cache: dict[Position, dict[Position, int]] = {}
        self._map_diameter: float | None = None
        self._uses_simulation_risk_summary = simulation is not None and (
            risk_at is None
            or getattr(risk_at, "__self__", None) is simulation.risk_map
        )
        self.sense = sense if sense is not None else (
            simulation.step if simulation is not None else None
        )
        self.true_state_at = true_state_at if true_state_at is not None else (
            simulation.hidden_state_at if simulation is not None else None
        )
        self.congestion_delay_probability = congestion_delay_probability
        self._movement_random = random.Random(derive_seed(seed, "movement"))
        default_risk = simulation.risk_map.risk if simulation is not None else None
        self.risk_at = risk_at if risk_at is not None else (
            default_risk if default_risk is not None else lambda _position: 0.0
        )
        self.planning_risk_at = (
            planning_risk_at if planning_risk_at is not None
            else risk_at if risk_at is not None
            else default_risk
        )
        self._risk_summary_static = cache_static_risk_summary or (
            risk_at is None and simulation is None
        )
        self._cached_mean_risk: float | None = (
            self._compute_mean_risk() if cache_static_risk_summary else None
        )
        if risk_at is None and simulation is None:
            self._cached_mean_risk = 0.0
        self._generator = PoissonTaskGenerator(
            warehouse, arrival_rate, derive_seed(seed, "tasks")
        )
        self._candidate_path_cache: tuple[
            tuple[object, ...], tuple[tuple[str, tuple[Position, ...]], ...]
        ] | None = None
        self._queue: deque[PickupDeliveryTask] = deque()
        self._robots: dict[str, _Robot] = {}
        self.tick = 0
        self.done = False
        self._assigned_task_ids: set[str] = set()
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> AssignmentObservation:
        """Reset queue, robots, clocks, and task RNG for deterministic replay."""
        if seed is not None:
            self.seed = seed
        self._generator.reset(derive_seed(self.seed, "tasks"))
        self._movement_random.seed(derive_seed(self.seed, "movement"))
        if self.simulation is not None:
            self.simulation.reset(self.seed)
            self._cached_mean_risk = None
        self._queue = deque()
        self._robots = {
            robot_id: _Robot(robot_id, position, idle_since=0)
            for robot_id, position in self.robot_starts.items()
        }
        self.tick = 0
        self.done = False
        self._assigned_task_ids = set()
        self._stall_monitor.reset()
        self._committed_plan: dict[str, list[Position]] = {}
        self._committed_goals: tuple = ()
        self._last_planning_call = False
        self._candidate_path_cache = None
        return self.observation()

    def observation(self) -> AssignmentObservation:
        """Return the policy-visible state and global feature vector."""
        robots = tuple(
            RobotSnapshot(
                robot_id=robot.robot_id,
                position=robot.position,
                idle=robot.idle,
                idle_time=self.tick - robot.idle_since if robot.idle else 0,
                task_id=robot.task.task_id if robot.task is not None else None,
            )
            for robot in self._robots.values()
        )
        unfinished = self._unfinished_count()
        mean_age = (
            fsum(self.tick - task.arrival_tick for task in self._queue)
            / len(self._queue)
            if self._queue
            else 0.0
        )
        global_features = (
            float(self.tick),
            float(self.arrival_horizon),
            float(len(self._queue)),
            float(unfinished),
            float(sum(robot.idle for robot in self._robots.values())),
            float(sum(not robot.idle for robot in self._robots.values())),
            mean_age,
            self._mean_risk(),
        )
        return AssignmentObservation(
            tick=self.tick,
            arrival_horizon=self.arrival_horizon,
            pending_tasks=tuple(self._queue),
            robots=robots,
            global_features=global_features,
        )

    def valid_actions(self) -> tuple[AssignmentAction, ...]:
        """Return assignments to the oldest task's nearest idle robots and wait."""
        if not self._queue:
            return (WaitAction(),)
        return self._actions_for_paths(self._candidate_paths(self._queue[0]))

    def decision_context(self) -> AssignmentDecisionContext:
        """Build the common policy input for greedy and learned baselines."""
        task = self._queue[0] if self._queue else None
        paths = self._candidate_paths(task) if task is not None else ()
        return AssignmentDecisionContext(
            observation=self.observation(),
            candidates=self._features_for_paths(task, paths),
            valid_actions=self._actions_for_paths(paths),
            extras=self.decision_extras() if self.rich_context else None,
        )

    def decision_extras(self) -> DecisionExtras:
        """Policy-visible extras for the v2 learners (see :class:`DecisionExtras`).

        Uses only the queue, robot positions, assigned tasks and static map
        distances. Busy-robot times ignore congestion delays, which the
        dispatcher cannot see.
        """
        task = self._queue[0] if self._queue else None
        busy = []
        for robot in self._robots.values():
            if robot.task is None:
                continue
            if robot.at_pickup:
                remaining = self.static_distance(robot.position, robot.task.delivery)
            else:
                remaining = (
                    self.static_distance(robot.position, robot.task.pickup)
                    + self.static_distance(robot.task.pickup, robot.task.delivery)
                )
            free_to_pickup = (
                self.static_distance(robot.task.delivery, task.pickup)
                if task is not None else 0.0
            )
            busy.append(BusyRobotFeatures(robot.robot_id, remaining, free_to_pickup))
        return DecisionExtras(
            map_diameter=self.map_diameter(),
            task_age=float(self.tick - task.arrival_tick) if task is not None else 0.0,
            task_trip_distance=(
                self.static_distance(task.pickup, task.delivery) if task is not None else 0.0
            ),
            busy_robots=tuple(busy),
        )

    def static_distance(self, start: Position, goal: Position) -> float:
        """Shortest 4-connected path length, cached per goal cell (static map)."""
        distances = self._distance_cache.get(goal)
        if distances is None:
            if len(self._distance_cache) >= 256:
                self._distance_cache.clear()
            distances = distance_map(self.warehouse, goal)
            self._distance_cache[goal] = distances
        if start not in distances:
            raise RuntimeError(f"no static path from {start} to {goal}")
        return float(distances[start])

    def map_diameter(self) -> float:
        """Longest shortest path between free cells (a map-size normaliser).

        Exact for maps up to 600 free cells; larger maps use repeated BFS
        sweeps from the farthest cell found, a tight lower bound on grids.
        """
        if self._map_diameter is None:
            cells = [
                (row, col)
                for row in range(self.warehouse.rows)
                for col in range(self.warehouse.cols)
                if self.warehouse.is_valid((row, col))
            ]
            if len(cells) <= 600:
                sources = cells
            else:
                sources, frontier = [], cells[0]
                for _ in range(4):
                    sources.append(frontier)
                    distances = distance_map(self.warehouse, frontier)
                    frontier = max(distances, key=lambda cell: (distances[cell], cell))
            diameter = 0
            for source in sources:
                diameter = max(diameter, max(distance_map(self.warehouse, source).values()))
            self._map_diameter = float(max(1, diameter))
        return self._map_diameter

    def candidate_features(self) -> tuple[CandidateFeatures, ...]:
        """Return feature rows for the current oldest-task robot candidates."""
        if not self._queue:
            return ()
        task = self._queue[0]
        return self._features_for_paths(task, self._candidate_paths(task))

    def _features_for_paths(
        self,
        task: PickupDeliveryTask | None,
        paths: tuple[tuple[str, tuple[Position, ...]], ...],
    ) -> tuple[CandidateFeatures, ...]:
        if task is None:
            return ()
        features = []
        for robot_id, path in paths:
            robot = self._robots[robot_id]
            path_risks = [self._checked_risk(position) for position in path[1:]]
            features.append(
                CandidateFeatures(
                    robot_id=robot_id,
                    pickup_path_distance=float(len(path) - 1),
                    pickup_path_risk_sum=fsum(path_risks),
                    robot_idle_time=float(self.tick - robot.idle_since),
                    pickup_path_risk_max=max(path_risks, default=0.0),
                )
            )
        return tuple(features)

    def step(self, action: AssignmentAction) -> AssignmentStep:
        """Apply an action, reward current unfinished work, then move and arrive."""
        if self.done:
            raise RuntimeError("episode is complete; call reset before stepping")
        actions = self.valid_actions()
        if action not in actions:
            raise ValueError(f"invalid action for current state: {action!r}")

        assigned_task: PickupDeliveryTask | None = None
        if isinstance(action, AssignAction):
            assigned_task = self._queue.popleft()
            if assigned_task.task_id in self._assigned_task_ids:
                raise RuntimeError(f"task assigned more than once: {assigned_task.task_id}")
            robot = self._robots[action.robot_id]
            route_to_pickup = next(
                (
                    path
                    for candidate_id, path in self._candidate_paths(assigned_task)
                    if candidate_id == action.robot_id
                ),
                None,
            )
            route_to_delivery = astar(
                self.warehouse, assigned_task.pickup, assigned_task.delivery
            )
            if route_to_pickup is None or route_to_delivery is None:
                raise RuntimeError("generated task unexpectedly has no valid route")
            robot.task = assigned_task
            robot.at_pickup = robot.position == assigned_task.pickup
            robot.route = (
                list(route_to_delivery)
                if robot.at_pickup
                else list(route_to_pickup) + route_to_delivery[1:]
            )
            robot.route_index = 0
            self._assigned_task_ids.add(assigned_task.task_id)

        progress_origins = {rid: robot.position for rid, robot in self._robots.items()}
        progress_goals = {
            rid: (
                robot.task.task_id,
                robot.task.delivery if robot.at_pickup else robot.task.pickup,
            )
            for rid, robot in self._robots.items()
            if robot.task is not None
        }

        # Charge once after assignment and before movement. New arrivals begin
        # accruing on the next transition; a completion pays this tick's cost.
        unfinished_for_reward = self._unfinished_count()
        self.tick += 1
        if self.sense is not None:
            sensed_risk = self.sense(
                {rid: robot.position for rid, robot in self._robots.items()}
            )
            if (
                self._uses_simulation_risk_summary
                and isinstance(sensed_risk, Mapping)
            ):
                risk_values = tuple(float(value) for value in sensed_risk.values())
                if risk_values:
                    self._cached_mean_risk = fsum(risk_values) / len(risk_values)
        completed: list[PickupDeliveryTask] = []
        planning_failed = False
        planning_time_seconds = 0.0
        self._last_planning_call = False
        proposed: dict[str, Position] = {
            robot.robot_id: robot.position for robot in self._robots.values()
        }
        if self.rolling_planner is None:
            for robot in self._robots.values():
                if robot.task is not None and robot.route is not None:
                    proposed[robot.robot_id] = robot.route[robot.route_index + 1]
        else:
            agents = self._planning_agents()
            planning_started = perf_counter()
            targets = self._rolling_targets(agents)
            planning_time_seconds += perf_counter() - planning_started
            planning_failed = targets is None
            if targets is not None:
                proposed.update(targets)

        direct_proposed = dict(proposed)
        replanned = False
        if self.rolling_planner is None:
            _, preview = self._resolve_execution(proposed, apply_hidden=False)
            if preview["execution_conflicts"]:
                agents = []
                for robot in self._robots.values():
                    goal = robot.position
                    if robot.task is not None:
                        goal = (
                            robot.task.delivery if robot.at_pickup
                            else robot.task.pickup
                        )
                    agents.append(Agent(robot.robot_id, robot.position, goal))
                planning_started = perf_counter()
                recovery = self._call_planner(agents, "whca_star", commit_steps=1)
                planning_time_seconds += perf_counter() - planning_started
                if recovery is not None:
                    proposed = {
                        robot_id: path[-1]
                        for robot_id, path in recovery.committed_paths.items()
                    }
                    replanned = True
                else:
                    planning_failed = True

        resolved, execution = self._resolve_execution(proposed)
        if resolved != proposed:
            self._committed_plan = {}
        progress = self._stall_monitor.observe(progress_goals, progress_origins, resolved)
        for robot in self._robots.values():
            origin = robot.position
            destination = resolved[robot.robot_id]
            robot.position = destination
            if self.rolling_planner is None and destination != origin:
                if replanned and destination != direct_proposed[robot.robot_id]:
                    if robot.task is not None:
                        goal = robot.task.delivery if robot.at_pickup else robot.task.pickup
                        route = astar(self.warehouse, destination, goal)
                        if route is None:
                            raise RuntimeError("recovery route became unreachable")
                        if not robot.at_pickup:
                            delivery = astar(
                                self.warehouse, robot.task.pickup, robot.task.delivery
                            )
                            if delivery is None:
                                raise RuntimeError("delivery route became unreachable")
                            route = route + delivery[1:]
                        robot.route = route
                        robot.route_index = 0
                else:
                    robot.route_index += 1
            task_for_robot = robot.task
            if task_for_robot is None:
                continue
            if not robot.at_pickup and robot.position == task_for_robot.pickup:
                robot.at_pickup = True
            if robot.at_pickup and robot.position == task_for_robot.delivery:
                completed.append(task_for_robot)
                robot.task = None
                robot.route = None
                robot.route_index = 0
                robot.at_pickup = False
                robot.idle_since = self.tick

        arrivals: list[PickupDeliveryTask] = []
        if self.tick <= self.arrival_horizon:
            arrivals = self._generator.generate(self.tick)
            self._queue.extend(arrivals)

        unfinished = self._unfinished_count()
        reward = -float(unfinished_for_reward)
        self.done = self.tick >= self.arrival_horizon and unfinished == 0
        info: dict[str, object] = {
            "assigned_task_id": assigned_task.task_id if assigned_task else None,
            "arrived_task_ids": tuple(task.task_id for task in arrivals),
            "completed_task_ids": tuple(task.task_id for task in completed),
            "unfinished_count": unfinished,
            "sojourn_time": fsum(
                self.tick - task.arrival_tick for task in completed
            ),
            "planning_failed": planning_failed,
            "planner_called": self._last_planning_call,
            "planning_time_seconds": planning_time_seconds,
            **execution,
            **progress,
        }
        return AssignmentStep(self.observation(), reward, self.done, info)

    def _call_planner(self, agents: list[Agent], planner: str, *, commit_steps: int):
        self._last_planning_call = True
        with deadline(self.planning_timeout_seconds, "planning_timeout"):
            return plan_whca_window(
                self.warehouse, agents, window_size=self.rolling_window,
                commit_steps=commit_steps, priority_start=self.tick - 1,
                planner=planner, ecbs_weight=self.ecbs_weight,
                ecbs_max_high_level_nodes=self.ecbs_max_high_level_nodes,
                risk_at=(lambda pos, _time: self._checked_planning_risk(pos))
                if self.planning_risk_weight > 0 else None,
                risk_weight=self.planning_risk_weight,
                risk_wait_penalty=self.planning_risk_wait_penalty,
            )

    def _rolling_targets(self, agents: list[Agent]) -> dict[str, Position] | None:
        """Reuse at most h moves; goal changes or observed deviations replan early."""
        goals = tuple((agent.agent_id, agent.goal) for agent in agents)
        reusable = goals == self._committed_goals and all(
            len(self._committed_plan.get(agent.agent_id, [])) > 1
            and self._committed_plan[agent.agent_id][0] == agent.start
            for agent in agents
        )
        if not reusable:
            plan = self._call_planner(
                agents, self.rolling_planner, commit_steps=self.rolling_commit_steps,
            )
            if plan is None:
                self._committed_plan = {}
                return None
            self._committed_plan = dict(plan.committed_paths)
            self._committed_goals = goals
        targets = {rid: path[1] for rid, path in self._committed_plan.items()}
        self._committed_plan = {rid: path[1:] for rid, path in self._committed_plan.items()}
        return targets

    def _resolve_execution(
        self,
        proposed: Mapping[str, Position],
        *,
        apply_hidden: bool = True,
    ) -> tuple[dict[str, Position], dict[str, int]]:
        """Apply hidden movement effects, then resolve vertex and edge conflicts."""
        origins = {rid: robot.position for rid, robot in self._robots.items()}
        targets = dict(proposed)
        delayed = blocked = 0
        for robot_id in sorted(targets):
            target = targets[robot_id]
            origin = origins[robot_id]
            if target == origin or self.true_state_at is None or not apply_hidden:
                continue
            state = self.true_state_at(target)
            if state == "BLOCKED":
                targets[robot_id] = origin
                blocked += 1
            elif (
                state == "CONGESTED"
                and self._movement_random.random()
                < self.congestion_delay_probability
            ):
                targets[robot_id] = origin
                delayed += 1

        conflicts = 0
        for first in sorted(targets):
            for second in sorted(targets):
                if first >= second:
                    continue
                if (
                    targets[first] == origins[second]
                    and targets[second] == origins[first]
                    and origins[first] != origins[second]
                ):
                    targets[first] = origins[first]
                    targets[second] = origins[second]
                    conflicts += 1

        entrants: dict[Position, list[str]] = {}
        for robot_id, target in targets.items():
            if target != origins[robot_id]:
                entrants.setdefault(target, []).append(robot_id)
        for robot_ids in entrants.values():
            for robot_id in sorted(robot_ids)[1:]:
                targets[robot_id] = origins[robot_id]
                conflicts += 1

        changed = True
        while changed:
            changed = False
            staying_positions = {
                origins[rid] for rid, target in targets.items()
                if target == origins[rid]
            }
            for robot_id in sorted(targets):
                if (
                    targets[robot_id] != origins[robot_id]
                    and targets[robot_id] in staying_positions
                ):
                    targets[robot_id] = origins[robot_id]
                    conflicts += 1
                    changed = True

        vertex_collisions = sum(
            targets[first] == targets[second]
            for index, first in enumerate(targets)
            for second in list(targets)[index + 1:]
        )
        edge_collisions = sum(
            targets[first] == origins[second]
            and targets[second] == origins[first]
            and origins[first] != origins[second]
            for index, first in enumerate(targets)
            for second in list(targets)[index + 1:]
        )
        if vertex_collisions or edge_collisions:
            raise RuntimeError("movement resolver produced a vertex or edge-swap conflict")
        return targets, {
            "movement_delays": delayed,
            "blocked_move_attempts": blocked,
            "execution_conflicts": conflicts,
            "committed_vertex_collisions": vertex_collisions,
            "committed_edge_swap_collisions": edge_collisions,
        }

    def _candidate_robots(self, task: PickupDeliveryTask) -> list[str]:
        return [
            robot_id for robot_id, _ in self._candidate_paths(task)
        ]

    def _candidate_paths(
        self, task: PickupDeliveryTask
    ) -> tuple[tuple[str, tuple[Position, ...]], ...]:
        state_key: tuple[object, ...] = (
            task.task_id,
            task.pickup,
            tuple(
                (
                    robot.robot_id,
                    robot.position,
                    robot.idle,
                    robot.task.task_id if robot.task is not None else None,
                )
                for robot in self._robots.values()
            ),
        )
        if (
            self._candidate_path_cache is not None
            and self._candidate_path_cache[0] == state_key
        ):
            return self._candidate_path_cache[1]
        distances: list[tuple[int, str, tuple[Position, ...]]] = []
        for robot in self._robots.values():
            if not robot.idle:
                continue
            path = astar(self.warehouse, robot.position, task.pickup)
            if path is not None:
                distances.append((len(path) - 1, robot.robot_id, tuple(path)))
        distances.sort()
        result = tuple(
            (robot_id, path)
            for _, robot_id, path in distances[: self.candidate_count]
        )
        self._candidate_path_cache = (state_key, result)
        return result

    def _planning_agents(self) -> list[Agent]:
        """Give rolling planning distinct goals when tasks share endpoints.

        The rolling planner requires unique goals. Busy robots receive their
        current task target first; any duplicate target is treated as a
        temporary yield waypoint for the lower-priority robot. Idle robots
        whose current cell is claimed as a busy robot's target also yield to
        a nearby unreserved cell so they do not make that target unreachable.
        """
        ordered = sorted(
            self._robots.values(),
            key=lambda robot: (
                robot.idle,
                robot.task.arrival_tick if robot.task is not None else self.tick,
                robot.robot_id,
            ),
        )
        requested: dict[str, Position] = {}
        for robot in ordered:
            requested[robot.robot_id] = (
                robot.position
                if robot.task is None
                else robot.task.delivery if robot.at_pickup else robot.task.pickup
            )

        goals: dict[str, Position] = {}
        claimed: set[Position] = set()
        duplicate_ids: list[str] = []
        for robot in ordered:
            goal = requested[robot.robot_id]
            if goal in claimed:
                duplicate_ids.append(robot.robot_id)
            else:
                goals[robot.robot_id] = goal
                claimed.add(goal)

        occupied = {robot.position for robot in ordered}
        for robot_id in duplicate_ids:
            robot = self._robots[robot_id]
            if robot.position not in claimed:
                yield_goal = robot.position
            else:
                candidates = []
                for row in range(self.warehouse.rows):
                    for col in range(self.warehouse.cols):
                        position = (row, col)
                        if (
                            self.warehouse.is_valid(position)
                            and position not in claimed
                            and position not in occupied
                        ):
                            path = astar(self.warehouse, robot.position, position)
                            if path is not None:
                                candidates.append((len(path), position))
                if not candidates:
                    # Leave the state explicit; the rolling planner will
                    # report failure if this map has no spare yield cell.
                    yield_goal = robot.position
                else:
                    _, yield_goal = min(candidates)
            goals[robot_id] = yield_goal
            claimed.add(yield_goal)

        return [
            Agent(robot.robot_id, robot.position, goals[robot.robot_id])
            for robot in ordered
        ]

    @staticmethod
    def _actions_for_paths(
        paths: tuple[tuple[str, tuple[Position, ...]], ...],
    ) -> tuple[AssignmentAction, ...]:
        return tuple(AssignAction(robot_id) for robot_id, _ in paths) + (
            WaitAction(),
        )

    def _unfinished_count(self) -> int:
        return len(self._queue) + sum(
            not robot.idle for robot in self._robots.values()
        )

    def _checked_risk(self, position: Position) -> float:
        risk = float(self.risk_at(position))
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"risk at {position} must be between 0 and 1")
        return risk

    def _checked_planning_risk(self, position: Position) -> float:
        risk = (
            0.0
            if self.planning_risk_at is None
            else float(self.planning_risk_at(position))
        )
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"planning risk at {position} must be between 0 and 1")
        return risk

    def _compute_mean_risk(self) -> float:
        risks = [
            self._checked_risk((row, col))
            for row in range(self.warehouse.rows)
            for col in range(self.warehouse.cols)
            if self.warehouse.is_valid((row, col))
        ]
        return fsum(risks) / len(risks) if risks else 0.0

    def _mean_risk(self) -> float:
        if self._cached_mean_risk is not None:
            return self._cached_mean_risk
        return self._compute_mean_risk()

    def refresh_risk_summary(self) -> float:
        """Refresh the cached mean after a caller updates a static risk snapshot."""
        if not self._risk_summary_static:
            raise RuntimeError(
                "risk summary caching is disabled for a dynamic risk callback"
            )
        self._cached_mean_risk = self._compute_mean_risk()
        return self._cached_mean_risk
