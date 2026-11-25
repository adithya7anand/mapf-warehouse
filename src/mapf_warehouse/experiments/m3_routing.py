"""Drop 6 routing executors for E6–E8.

``live_episode`` executes one MovingAI instance under the shared hidden
congestion process: sparse reports update the M1 risk map, a planner proposes
the next move, hidden BLOCKED/CONGESTED states reject or delay entries, and the
shared execution rules prevent collisions. ``rolling_replay`` is the same
receding-horizon loop without congestion; it is deterministic, so a repeated
controller state proves that this controller never reaches the goal state.
``one_shot`` evaluates full-trip planners against validated paths.
"""

import csv
import hashlib
import random
from collections.abc import Callable, Mapping
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from time import perf_counter

from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.benchmarks.aisle_segments import validate_aisle_segments
from mapf_warehouse.benchmarks.movingai import (
    connected_components,
    generate_instances,
    load_map,
    load_scenarios,
)
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m3_config import (
    MAPPING_DIRECTORY,
    SNAPSHOT_DIRECTORY,
    M3Config,
)
from mapf_warehouse.models import Agent, Position, Warehouse
from mapf_warehouse.probabilistic.io import load_hmm_model
from mapf_warehouse.simulation.deadlines import DeadlineExceeded, deadline
from mapf_warehouse.simulation.environment import SimulationEnvironment
from mapf_warehouse.simulation.progress import StallMonitor
from mapf_warehouse.simulation.random_seeds import derive_seed

RiskAt = Callable[[Position], float]


@lru_cache(maxsize=8)
def proposal_map(root: str, name: str) -> Warehouse:
    """Cached read-only proposal map; callers must not mutate its obstacles."""
    return load_map(Path(root) / "data/movingai" / f"{name}.map")


@lru_cache(maxsize=8)
def segment_mapping(root: str, name: str) -> dict[Position, str]:
    path = Path(root) / MAPPING_DIRECTORY / f"segment_mapping_{name}.csv"
    with path.open(newline="") as stream:
        mapping = {(int(r["row"]), int(r["col"])): r["segment_id"] for r in csv.DictReader(stream)}
    validate_aisle_segments(proposal_map(root, name), mapping)
    return mapping


@lru_cache(maxsize=8)
def risk_snapshot(root: str, name: str) -> dict[Position, float]:
    """Historical static D5-C2 segment-HMM snapshot (timestep 1 only)."""
    path = Path(root) / SNAPSHOT_DIRECTORY / f"segment_hmm_{name}.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["timestep"] for r in rows} != {"1"}:
        raise ValueError("the D5 snapshot is expected to hold only timestep 1")
    return {(int(r["row"]), int(r["col"])): float(r["risk"]) for r in rows}


@lru_cache(maxsize=64)
def _valid_rows(root: str, name: str, scenario: int) -> tuple[tuple[Position, Position], ...]:
    warehouse = proposal_map(root, name)
    component = {cell: index for index, cells in enumerate(connected_components(warehouse))
                 for cell in cells}
    rows = load_scenarios(Path(root) / "data/movingai" / f"{name}-random-{scenario}.scen")
    return tuple((r["start"], r["goal"]) for r in rows
                 if warehouse.is_valid(r["start"]) and warehouse.is_valid(r["goal"])
                 and component[r["start"]] == component[r["goal"]])


def scenario_instance(root: Path, name: str, scenario: int, fleet: int) -> list[Agent]:
    """First ``fleet`` connected rows in file order with unique starts and goals.

    Smaller fleets are prefixes of larger ones, which matches the historical
    D5 instance selection when the first rows have distinct endpoints.
    """
    agents: list[Agent] = []
    starts: set[Position] = set()
    goals: set[Position] = set()
    for start, goal in _valid_rows(str(root), name, scenario):
        if start in starts or goal in goals:
            continue
        starts.add(start)
        goals.add(goal)
        agents.append(Agent(f"R{len(agents) + 1:02d}", start, goal))
        if len(agents) == fleet:
            return agents
    raise ValueError(f"{name} scenario {scenario} lacks {fleet} unique connected rows")


def small_instance(root: Path, name: str, seed: int, window_index: int, rows: int, cols: int,
                   max_fleet: int) -> tuple[Warehouse, list[Agent], Position]:
    """Seeded window of a proposal map and nested start/goal pairs.

    Only the window's largest 4-connected component stays passable. Instances
    for fewer robots use the first agents, so fleet size varies on fixed geometry.
    """
    full = proposal_map(str(root), name)
    if rows > full.rows or cols > full.cols:
        raise ValueError("window larger than the map")
    label = f"{name}:{window_index}"
    rng = random.Random(derive_seed(seed, f"m3-small-window:{label}"))
    for _ in range(1000):
        r0, c0 = rng.randrange(full.rows - rows + 1), rng.randrange(full.cols - cols + 1)
        blocked = {(r, c) for r in range(rows) for c in range(cols)
                   if not full.is_valid((r0 + r, c0 + c))}
        components = connected_components(Warehouse(rows, cols, blocked))
        if not components or len(components[0]) < 4 * max_fleet:
            continue
        keep = components[0]
        window = Warehouse(rows, cols, {(r, c) for r in range(rows) for c in range(cols)
                                        if (r, c) not in keep})
        agents = generate_instances(window, max_fleet, 1,
                                    derive_seed(seed, f"m3-small-agents:{label}"))[0]
        return window, agents, (r0, c0)
    raise ValueError("no usable window found")


def resolve_moves(proposed: Mapping[str, Position], origins: Mapping[str, Position], *,
                  state_at: Callable[[Position], str] | None, rng: random.Random,
                  delay_probability: float) -> tuple[dict[str, Position], dict[str, int]]:
    """The shared simulator's execution rules (TaskAssignmentEnvironment).

    Hidden BLOCKED entries are rejected, CONGESTED entries are delayed with
    probability q, swaps and contested cells keep the losing robots in place,
    and any remaining vertex or edge-swap collision raises.
    """
    targets = dict(proposed)
    delayed = blocked = 0
    for robot_id in sorted(targets):
        target, origin = targets[robot_id], origins[robot_id]
        if target == origin or state_at is None:
            continue
        state = state_at(target)
        if state == "BLOCKED":
            targets[robot_id] = origin
            blocked += 1
        elif state == "CONGESTED" and rng.random() < delay_probability:
            targets[robot_id] = origin
            delayed += 1
    conflicts = 0
    ordered = sorted(targets)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            if (targets[first] == origins[second] and targets[second] == origins[first]
                    and origins[first] != origins[second]):
                targets[first], targets[second] = origins[first], origins[second]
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
        staying = {origins[rid] for rid, target in targets.items() if target == origins[rid]}
        for robot_id in sorted(targets):
            if targets[robot_id] != origins[robot_id] and targets[robot_id] in staying:
                targets[robot_id] = origins[robot_id]
                conflicts += 1
                changed = True
    names = list(targets)
    vertex = sum(targets[a] == targets[b] for i, a in enumerate(names) for b in names[i + 1:])
    swaps = sum(targets[a] == origins[b] and targets[b] == origins[a] and origins[a] != origins[b]
                for i, a in enumerate(names) for b in names[i + 1:])
    if vertex or swaps:
        raise RuntimeError("movement resolver produced a vertex or edge-swap conflict")
    return targets, {"movement_delays": delayed, "blocked_move_attempts": blocked,
                     "execution_conflicts": conflicts, "committed_vertex_collisions": vertex,
                     "committed_edge_swap_collisions": swaps}


def plan_prefix(warehouse: Warehouse, agents: list[Agent], *, planner: str, window_size: int,
                commit_steps: int, priority_start: int, ecbs_weight: float,
                ecbs_max_high_level_nodes: int | None, risk_at: RiskAt | None,
                risk_weight: float, risk_wait_penalty: float) -> tuple[dict | None, str]:
    """Return ``commit_steps + 1`` positions per robot, or ``None`` with a reason.

    CA* (input-order prioritized planning) plans full trips and is risk-blind;
    its whole plan is checked for conflicts. WHCA* and ECBS use the shared
    rolling-window API with a current-state risk snapshot.
    """
    if planner == "ca_star":
        paths = prioritized_planning(warehouse, agents)
        if paths is None:
            return None, "no_plan"
        if detect_conflicts(paths):
            return None, "invalid_plan"
        return {rid: (path + [path[-1]] * commit_steps)[:commit_steps + 1]
                for rid, path in paths.items()}, ""
    callback = (lambda position, _time: risk_at(position)) if risk_weight > 0 else None
    plan = plan_whca_window(
        warehouse, agents, window_size=window_size, commit_steps=commit_steps,
        priority_start=priority_start, planner=planner, ecbs_weight=ecbs_weight,
        ecbs_max_high_level_nodes=ecbs_max_high_level_nodes, risk_at=callback,
        risk_weight=risk_weight, risk_wait_penalty=risk_wait_penalty,
    )
    return (None, "no_window") if plan is None else (plan.committed_paths, "")


def _last_arrivals(trajectories: Mapping[str, list[Position]], goals: Mapping[str, Position]):
    arrivals = {}
    for robot_id, path in trajectories.items():
        if path[-1] != goals[robot_id]:
            arrivals[robot_id] = None
            continue
        index = len(path) - 1
        while index > 0 and path[index - 1] == goals[robot_id]:
            index -= 1
        arrivals[robot_id] = index
    return arrivals


def live_episode(job: dict, config: M3Config, root: Path = ROOT) -> dict:
    """One-shot routing under live hidden congestion; returns metrics and tick rows.

    Arrival time is the last entry to the goal, so SOC matches the CBS cost
    definition. Planning timeouts end the episode, as in the shared harness;
    a planner returning no plan holds every robot for that tick.
    """
    started = perf_counter()
    name, seed = job["map_name"], job["seed"]
    warehouse = proposal_map(str(root), name)
    mapping = segment_mapping(str(root), name)
    agents = scenario_instance(root, name, job["scenario"], job["fleet"])
    ids = [agent.agent_id for agent in agents]
    goals = {agent.agent_id: agent.goal for agent in agents}
    positions = {agent.agent_id: agent.start for agent in agents}
    lower_bound = sum(distance_map(warehouse, a.goal)[a.start] for a in agents)
    simulation = SimulationEnvironment(
        warehouse, seed=seed, missing_probability=config.missing_probability,
        model=config.model(), risk_model=load_hmm_model(root / config.risk_model_path),
        cell_to_segment=mapping,
    )
    representatives: dict[str, Position] = {}
    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            if (row, col) in mapping:
                representatives.setdefault(mapping[(row, col)], (row, col))
    digest = hashlib.sha256()

    def advance() -> None:
        simulation.step(positions)
        digest.update("".join(simulation.hidden_state_at(p)[0]
                              for p in representatives.values()).encode())

    condition = job["condition"]
    if condition == "hmm_risk":
        risk = simulation.risk_map.risk
    elif condition == "oracle_risk":
        def risk(position: Position) -> float:
            return float(simulation.hidden_state_at(position) != "FREE")
    else:
        def risk(_position: Position) -> float:
            return 0.0
    movement = random.Random(derive_seed(seed, "movement"))
    monitor = StallMonitor(warehouse, config.stall_threshold)
    trajectories = {rid: [positions[rid]] for rid in ids}
    ticks: list[dict] = []
    plan_times: list[float] = []
    failure_reasons: dict[str, int] = {}
    checkpoints: dict[str, str] = {}
    cache: dict[str, list[Position]] = {}
    timed_out_call = None
    status, error = "step_cap", None
    try:
        with deadline(config.episode_timeout_seconds, "episode_timeout"):
            for _ in range(config.congestion_warmup_steps):
                advance()
            checkpoints["0"] = digest.hexdigest()
            for tick in range(1, config.max_steps + 1):
                advance()
                if tick % 50 == 0:
                    checkpoints[str(tick)] = digest.hexdigest()
                called = failed = False
                elapsed = 0.0
                reusable = bool(cache) and all(len(cache[rid]) > 1 and cache[rid][0] == positions[rid]
                                               for rid in ids)
                if not reusable:
                    called = True
                    active = [Agent(rid, positions[rid], goals[rid]) for rid in ids]
                    clock = perf_counter()
                    try:
                        with deadline(config.planning_timeout_seconds, "planning_timeout"):
                            committed, reason = plan_prefix(
                                warehouse, active, planner=job["planner"],
                                window_size=job["window_size"], commit_steps=job["commit_steps"],
                                priority_start=tick - 1, ecbs_weight=job["ecbs_weight"],
                                ecbs_max_high_level_nodes=config.ecbs_max_high_level_nodes,
                                risk_at=risk, risk_weight=job["risk_weight"],
                                risk_wait_penalty=job["risk_wait_penalty"],
                            )
                    except DeadlineExceeded as exc:
                        if exc.kind == "planning_timeout":
                            timed_out_call = perf_counter() - clock
                        raise
                    elapsed = perf_counter() - clock
                    plan_times.append(elapsed)
                    cache = {rid: list(path) for rid, path in committed.items()} if committed else {}
                    if committed is None:
                        failed = True
                        failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                if cache:
                    proposed = {rid: cache[rid][1] for rid in ids}
                    cache = {rid: path[1:] for rid, path in cache.items()}
                else:
                    proposed = dict(positions)
                planned_waits = sum(proposed[r] == positions[r] != goals[r] for r in ids)
                resolved, execution = resolve_moves(
                    proposed, positions, state_at=simulation.hidden_state_at, rng=movement,
                    delay_probability=config.delay_probability,
                )
                if resolved != proposed:
                    cache = {}
                busy = {rid: ("goal", goals[rid]) for rid in ids if positions[rid] != goals[rid]}
                progress = monitor.observe(busy, positions, resolved)
                moves = sum(resolved[r] != positions[r] for r in ids)
                positions = resolved
                for rid in ids:
                    trajectories[rid].append(positions[rid])
                at_goal = sum(positions[r] == goals[r] for r in ids)
                ticks.append({
                    "tick": tick, "planner_called": called, "planning_failed": failed,
                    "planning_seconds": elapsed, "planned_waits": planned_waits,
                    "moves": moves, **execution, "stall_event": progress["stall_event"],
                    "stalled_robot_count": progress["stalled_robot_count"],
                    "no_progress_robot_count": progress["no_progress_robot_count"],
                    "nonfree_occupancy": sum(simulation.hidden_state_at(p) != "FREE"
                                             for p in positions.values()),
                    "eligible_segments": sum(v is not None
                                             for v in simulation.last_reporters.values()),
                    "at_goal": at_goal,
                })
                if at_goal == len(ids):
                    status = "complete"
                    break
    except DeadlineExceeded as exc:
        status, error = exc.kind, str(exc)
    arrivals = _last_arrivals(trajectories, goals)
    complete = status == "complete"
    soc = sum(arrivals.values()) if complete else None
    remaining = sum(distance_map(warehouse, goals[r])[positions[r]] for r in ids)
    total = {key: sum(t[key] for t in ticks) for key in (
        "planner_called", "planning_failed", "planned_waits", "moves", "movement_delays",
        "blocked_move_attempts", "execution_conflicts", "committed_vertex_collisions",
        "committed_edge_swap_collisions", "stall_event", "stalled_robot_count",
        "nonfree_occupancy", "eligible_segments")}
    sorted_times = sorted(plan_times)
    metrics = {
        "status": status, "error": error, "complete": complete, "ticks": len(ticks),
        "agents": len(ids), "agents_at_goal": sum(positions[r] == goals[r] for r in ids),
        "sum_of_costs": soc, "makespan": max(arrivals.values()) if complete else None,
        "free_flow_lower_bound": lower_bound,
        "soc_over_lower_bound": soc / lower_bound if complete and lower_bound else None,
        "remaining_distance": remaining,
        "planner_calls": total["planner_called"], "planner_failures": total["planning_failed"],
        "failure_reasons": failure_reasons,
        # A timed-out call ends the episode; it is reported here, not in the
        # completed-call statistics below.
        "timed_out_planning_call_seconds": timed_out_call,
        "planning_seconds_total": sum(plan_times),
        "planning_seconds_mean": sum(plan_times) / len(plan_times) if plan_times else None,
        "planning_seconds_p95": sorted_times[min(len(sorted_times) - 1,
                                                 int(0.95 * len(sorted_times)))]
        if sorted_times else None,
        "planning_seconds_max": sorted_times[-1] if sorted_times else None,
        "planned_wait_robot_ticks": total["planned_waits"], "physical_moves": total["moves"],
        "movement_delays": total["movement_delays"],
        "blocked_move_attempts": total["blocked_move_attempts"],
        "execution_conflicts": total["execution_conflicts"],
        "committed_vertex_collisions": total["committed_vertex_collisions"],
        "committed_edge_swap_collisions": total["committed_edge_swap_collisions"],
        "stall_events": total["stall_event"], "stalled_robot_steps": total["stalled_robot_count"],
        "max_no_progress_streak": monitor.max_streak, "stall_threshold": config.stall_threshold,
        "nonfree_occupancy_robot_ticks": total["nonfree_occupancy"],
        "eligible_segment_ticks": total["eligible_segments"],
        "segment_ticks": len(ticks) * len(representatives),
        "hidden_digests": checkpoints, "episode_wall_seconds": perf_counter() - started,
    }
    return {"metrics": metrics, "ticks": ticks}


def rolling_replay(warehouse: Warehouse, agents: list[Agent], *, planner: str, window_size: int,
                   commit_steps: int, ecbs_weight: float = 1.5,
                   ecbs_max_high_level_nodes: int | None = 25, risk_at: RiskAt | None = None,
                   risk_weight: float = 0.0, risk_wait_penalty: float = 0.0,
                   rotate_priority: bool = True, max_steps: int = 1000) -> dict:
    """Deterministic receding-horizon execution without congestion.

    Every robot follows its committed prefix exactly. The controller state is
    the joint configuration plus, for WHCA* with rotation, the priority index.
    A repeated state is a proven cycle of this deterministic controller, not a
    proof that the instance is unsolvable.
    """
    ids = [agent.agent_id for agent in agents]
    goals = {agent.agent_id: agent.goal for agent in agents}
    positions = {agent.agent_id: agent.start for agent in agents}
    trajectories = {rid: [positions[rid]] for rid in ids}
    seen: dict[tuple, int] = {}
    calls = failures = no_change_calls = 0
    plan_seconds = 0.0
    tick = 0
    status, cycle = "step_cap", None
    last_call = None
    while True:
        if all(positions[r] == goals[r] for r in ids):
            status = "complete"
            break
        priority = tick % len(ids) if planner == "whca_star" and rotate_priority else 0
        state = (tuple(positions[r] for r in ids), priority)
        if state in seen:
            status = "cycle"
            cycle = {"first_tick": seen[state], "repeat_tick": tick, "kind": last_call,
                     "positions": {r: list(positions[r]) for r in ids}}
            break
        seen[state] = tick
        if tick >= max_steps:
            break
        active = [Agent(rid, positions[rid], goals[rid]) for rid in ids]
        clock = perf_counter()
        committed, _reason = plan_prefix(
            warehouse, active, planner=planner, window_size=window_size,
            commit_steps=commit_steps, priority_start=priority, ecbs_weight=ecbs_weight,
            ecbs_max_high_level_nodes=ecbs_max_high_level_nodes, risk_at=risk_at,
            risk_weight=risk_weight, risk_wait_penalty=risk_wait_penalty,
        )
        plan_seconds += perf_counter() - clock
        calls += 1
        if committed is None:
            failures += 1
            last_call = "planner_failure"
            committed = {rid: [positions[rid]] * 2 for rid in ids}
        elif all(committed[r][-1] == positions[r] and len(set(committed[r])) == 1 for r in ids):
            no_change_calls += 1
            last_call = "all_wait"
        else:
            last_call = "moved"
        for step in range(1, len(next(iter(committed.values())))):
            for rid in ids:
                positions[rid] = committed[rid][step]
                trajectories[rid].append(positions[rid])
            tick += 1
    if detect_conflicts(trajectories):
        status = "invalid"
    arrivals = _last_arrivals(trajectories, goals)
    complete = status == "complete"
    return {
        "status": status, "ticks": tick, "planner_calls": calls, "planner_failures": failures,
        "all_wait_calls": no_change_calls, "planning_seconds_total": plan_seconds,
        "sum_of_costs": sum(arrivals.values()) if complete else None,
        "makespan": max(arrivals.values()) if complete else None,
        "agents_at_goal": sum(positions[r] == goals[r] for r in ids), "cycle": cycle,
        "final_positions": {r: list(positions[r]) for r in ids},
    }


def validate_paths(warehouse: Warehouse, agents: list[Agent],
                   paths: Mapping[str, list[Position]] | None) -> str | None:
    """Return a failure reason, or None for a valid conflict-free solution."""
    if paths is None:
        return "no_solution"
    if set(paths) != {agent.agent_id for agent in agents}:
        return "agent_set"
    for agent in agents:
        path = paths[agent.agent_id]
        if not path or path[0] != agent.start or path[-1] != agent.goal:
            return "endpoints"
        if any(not warehouse.is_valid(cell) for cell in path):
            return "impassable_cell"
        if any(abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1 for a, b in pairwise(path)):
            return "illegal_move"
    return "conflict" if detect_conflicts(dict(paths)) else None


def one_shot(warehouse: Warehouse, agents: list[Agent], planner: str, *, ecbs_weight: float = 1.5,
             max_high_level_nodes: int | None = None) -> dict:
    """Full-trip CBS, CA* or ECBS with path validation and last-arrival SOC."""
    clock = perf_counter()
    if planner == "cbs":
        paths = cbs(warehouse, agents, max_high_level_nodes=max_high_level_nodes)
    elif planner == "ca_star":
        paths = prioritized_planning(warehouse, agents)
    elif planner == "ecbs_full_trip":
        paths = ecbs(warehouse, agents, weight=ecbs_weight, max_high_level_nodes=max_high_level_nodes)
    else:
        raise ValueError(f"unknown one-shot planner {planner!r}")
    seconds = perf_counter() - clock
    reason = validate_paths(warehouse, agents, paths)
    if reason is not None:
        return {"status": "invalid" if reason != "no_solution" else "no_solution",
                "failure_reason": reason, "planning_seconds_total": seconds}
    arrivals = _last_arrivals(paths, {a.agent_id: a.goal for a in agents})
    return {"status": "complete", "failure_reason": None, "planning_seconds_total": seconds,
            "sum_of_costs": sum(arrivals.values()), "makespan": max(arrivals.values())}


def single_agent_window(warehouse: Warehouse, agent: Agent, *, planner: str, window_size: int,
                        commit_steps: int, risk_at: RiskAt | None, risk_weight: float,
                        risk_wait_penalty: float, ecbs_weight: float) -> dict | None:
    """One robot alone (no reservations): committed prefix and full window path."""
    callback = (lambda position, _time: risk_at(position)) if risk_weight > 0 else None
    plan = plan_whca_window(
        warehouse, [agent], window_size=window_size, commit_steps=commit_steps,
        priority_start=0, planner=planner, ecbs_weight=ecbs_weight,
        ecbs_max_high_level_nodes=None, risk_at=callback, risk_weight=risk_weight,
        risk_wait_penalty=risk_wait_penalty,
    )
    if plan is None:
        return None
    distances = distance_map(warehouse, agent.goal)
    window = plan.window_paths[agent.agent_id]
    committed = plan.committed_paths[agent.agent_id]
    return {"committed_all_wait": len(set(committed)) == 1,
            "window_end_distance": distances[window[-1]],
            "start_distance": distances[agent.start],
            "window_progress": distances[window[-1]] < distances[agent.start]}
