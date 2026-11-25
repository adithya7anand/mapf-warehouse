"""Drop 6 (M3 E6–E8) executors, deferral bounds, references and pipeline."""

import heapq
import itertools
import json
import random
import subprocess
import sys
from dataclasses import replace
from time import monotonic

import pytest

from mapf_warehouse.algorithms.distances import distance_map
from mapf_warehouse.algorithms.whca_star import plan_whca_window
from mapf_warehouse.assignment import TaskAssignmentEnvironment
from mapf_warehouse.experiments.config import ROOT
from mapf_warehouse.experiments.m3_config import M3Config, smoke_config
from mapf_warehouse.experiments.m3_report import e6_tables, e8_tables, summarize_m3
from mapf_warehouse.experiments.m3_routing import (
    live_episode,
    one_shot,
    resolve_moves,
    rolling_replay,
    scenario_instance,
    small_instance,
)
from mapf_warehouse.experiments.m3_study import _live, jobs_for, run_study
from mapf_warehouse.models import Agent, Warehouse
from mapf_warehouse.simulation.random_seeds import derive_seed

PROTOCOL = json.loads((ROOT / "configs/experiments/protocol.json").read_text())
MAP = "warehouse-10-20-10-2-1"


@pytest.mark.parametrize("values", [
    {"evaluation_seeds": (9000,) * 10}, {"validation_seeds": (20000, 9001, 9002, 9003, 9004)},
    {"evaluation_scenarios": (21, *range(2, 11))}, {"sweep_windows": (8,)},
    {"sweep_risk_weights": (0.0, 1.0)}, {"sweep_risk_weights": (0.3,)}, {"planners": ("ca_star",)},
    {"conditions": ("hmm_risk",)}, {"sweep_fleet": 6}, {"ecbs_weight": 0.9},
    {"commit_steps": 9}, {"small_fleets": (1, 2)}, {"budget_seconds": float("nan")},
    {"evaluation_scenarios": (26, *range(2, 11))}, {"max_steps": True},
])
def test_m3_config_rejects_invalid_or_leaking_design(values):
    with pytest.raises(ValueError):
        M3Config(**values)


def test_job_grid_counts_and_seed_discipline():
    final = [job["parameters"] for job in jobs_for(M3Config(), final=True)]
    pilot = [job["parameters"] for job in jobs_for(M3Config(), final=False)]
    counts = {(kind, study): sum(j["kind"] == kind and j["study"] == study for j in final)
              for kind, study in (("live", "E6"), ("live", "E7"), ("static", "E7"), ("small", "E8"))}
    # E6: 2 maps x 10 instances x 2 fleets x (CA* + 2 rolling planners x 3 conditions).
    # E7: 2 maps x 5 instances x (7 WHCA* + 9 ECBS levels). E8: 2 maps x 10 seeds x 5 windows.
    assert counts == {("live", "E6"): 280, ("live", "E7"): 160, ("static", "E7"): 10,
                      ("small", "E8"): 100}
    held_out = set(PROTOCOL["seed_splits"]["evaluation"])
    assert {j["seed"] for j in final if "seed" in j} <= held_out
    assert not {j["seed"] for j in pilot if "seed" in j} & held_out
    assert {j["scenario"] for j in pilot if j["kind"] == "live"} == {21}
    assert all(j["window_size"] is None and j["risk_weight"] == 0
               for j in final if j.get("planner") == "ca_star")
    sweep = [j for j in final if j["study"] == "E7" and j["kind"] == "live"]
    assert all(j[j["factor"]] == j["level"] and j["condition"] == "hmm_risk" for j in sweep)
    assert len({json.dumps(j, sort_keys=True) for j in final}) == len(final)


# Recorded from examples/benchmark_m3_proposal_maps.case_instances(..., 2, 1), the
# selector behind the historical D5-C2/C4 risk runs (about a minute to recompute).
HISTORICAL_D5_PAIRS = {
    ("warehouse-10-20-10-2-1", 1): [((57, 143), (16, 10)), ((28, 134), (6, 91))],
    ("warehouse-10-20-10-2-1", 2): [((40, 3), (11, 124)), ((18, 20), (61, 99))],
    ("warehouse-10-20-10-2-1", 3): [((59, 4), (41, 153)), ((39, 23), (22, 74))],
    ("warehouse-10-20-10-2-1", 4): [((15, 156), (30, 69)), ((37, 143), (16, 14))],
    ("warehouse-10-20-10-2-1", 5): [((39, 2), (16, 124)), ((15, 19), (43, 78))],
    ("warehouse-10-20-10-2-2", 1): [((21, 151), (57, 145)), ((32, 6), (8, 48))],
    ("warehouse-10-20-10-2-2", 2): [((74, 31), (60, 8)), ((5, 79), (9, 18))],
    ("warehouse-10-20-10-2-2", 3): [((14, 12), (43, 21)), ((18, 157), (58, 127))],
    ("warehouse-10-20-10-2-2", 4): [((40, 23), (49, 27)), ((7, 167), (13, 99))],
    ("warehouse-10-20-10-2-2", 5): [((2, 119), (36, 145)), ((67, 21), (18, 30))],
}


def test_scenario_instances_are_nested_and_match_the_historical_d5_selection():
    for (name, scenario), pairs in HISTORICAL_D5_PAIRS.items():
        ours = scenario_instance(ROOT, name, scenario, 2)
        assert [(a.start, a.goal) for a in ours] == pairs
    eight = scenario_instance(ROOT, MAP, 3, 8)
    assert scenario_instance(ROOT, MAP, 3, 4) == eight[:4]
    assert len({a.start for a in eight}) == len({a.goal for a in eight}) == 8


def test_small_windows_are_seeded_connected_and_nested():
    from mapf_warehouse.benchmarks.movingai import connected_components
    first = small_instance(ROOT, MAP, 20000, 0, 12, 24, 6)
    again = small_instance(ROOT, MAP, 20000, 0, 12, 24, 6)
    other = small_instance(ROOT, MAP, 20000, 1, 12, 24, 6)
    assert first[2] == again[2] and first[1] == again[1]
    assert (first[2], first[1]) != (other[2], other[1])
    window, agents, _ = first
    components = connected_components(window)
    assert len(components) == 1
    assert all(a.start in components[0] and a.goal in components[0] for a in agents)
    assert len({a.start for a in agents}) == len({a.goal for a in agents}) == 6


def test_resolver_matches_the_shared_environment_rules():
    rng = random.Random(7)
    warehouse = Warehouse(4, 4, set())
    cells = [(r, c) for r in range(4) for c in range(4)]
    for trial in range(200):
        starts = dict(zip((f"robot-{i}" for i in range(5)), rng.sample(cells, 5), strict=True))
        states = {cell: rng.choice(("FREE", "CONGESTED", "BLOCKED")) for cell in cells}
        proposed = {rid: rng.choice([p, *warehouse.get_neighbors(p)]) for rid, p in starts.items()}
        environment = TaskAssignmentEnvironment(
            warehouse, starts, arrival_rate=0.0, arrival_horizon=5, candidate_count=1, seed=trial,
            true_state_at=states.__getitem__, congestion_delay_probability=0.5)
        expected = environment._resolve_execution(proposed)
        actual = resolve_moves(proposed, starts, state_at=states.__getitem__,
                               rng=random.Random(derive_seed(trial, "movement")),
                               delay_probability=0.5)
        assert actual == expected


def _lone_window(warehouse, agent, risk, beta, eta, planner, window):
    plan = plan_whca_window(warehouse, [agent], window_size=window, commit_steps=1,
                            planner=planner, risk_at=lambda p, _t: risk[p], risk_weight=beta,
                            risk_wait_penalty=eta, ecbs_max_high_level_nodes=None)
    return plan.window_paths[agent.agent_id]


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_lone_robot_window_bounds_hold_on_random_static_risk(planner):
    """beta*(max-min risk) < 1 forces net window progress; < 1+eta forbids a first wait."""
    rng = random.Random(11 if planner == "ecbs" else 12)
    checked = 0
    for _ in range(120):
        rows, cols = rng.randint(3, 6), rng.randint(3, 7)
        obstacles = {(r, c) for r in range(rows) for c in range(cols) if rng.random() < 0.15}
        warehouse = Warehouse(rows, cols, obstacles)
        free = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in obstacles]
        if len(free) < 2:
            continue
        start, goal = rng.sample(free, 2)
        distances = distance_map(warehouse, goal)
        if start not in distances:
            continue
        low, high = sorted((rng.random(), rng.random()))
        risk = {cell: rng.uniform(low, high) for cell in free}
        spread = max(risk.values()) - min(risk.values())
        eta = rng.choice((0.0, 0.5, 1.3))
        window = rng.randint(2, 6)
        agent = Agent("R", start, goal)
        beta = rng.uniform(0, 0.999 / spread) if spread else 3.0
        path = _lone_window(warehouse, agent, risk, beta, eta, planner, window)
        assert distances[path[-1]] < distances[start] or path[-1] == goal
        beta = rng.uniform(0, 0.999 * (1 + eta) / spread) if spread else 3.0
        path = _lone_window(warehouse, agent, risk, beta, eta, planner, window)
        assert path[1] != start
        checked += 1
    assert checked > 60


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_lone_rolling_robot_arrives_when_beta_times_risk_range_is_below_one(planner):
    """Receding-horizon termination for one robot under fixed risk, any h <= w and eta."""
    rng = random.Random(21 if planner == "ecbs" else 22)
    checked = 0
    for _ in range(80):
        rows, cols = rng.randint(3, 6), rng.randint(3, 8)
        obstacles = {(r, c) for r in range(rows) for c in range(cols) if rng.random() < 0.15}
        warehouse = Warehouse(rows, cols, obstacles)
        free = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in obstacles]
        if len(free) < 2:
            continue
        start, goal = rng.sample(free, 2)
        distances = distance_map(warehouse, goal)
        if start not in distances:
            continue
        risk = {cell: rng.random() for cell in free}
        spread = max(risk.values()) - min(risk.values())
        beta = rng.uniform(0, 0.99 / spread)
        window = rng.randint(2, 6)
        commit = rng.randint(1, window)
        result = rolling_replay(warehouse, [Agent("R", start, goal)], planner=planner,
                                window_size=window, commit_steps=commit,
                                risk_at=risk.__getitem__, risk_weight=beta,
                                risk_wait_penalty=rng.choice((0.0, 1.3)), rotate_priority=False,
                                max_steps=2000)
        assert result["status"] == "complete"
        if planner == "ecbs":
            # The optimal window value drops by >= 1 - beta*spread per executed step.
            start_value = window * (1 + beta * max(risk.values())) + distances[start]
            assert result["ticks"] <= start_value / (1 - beta * spread) + 1e-9
        checked += 1
    assert checked > 40


def _corridor_field():
    """Low-risk bay before a high-risk band on the only route to the goal."""
    warehouse = Warehouse(3, 9, set())
    risk = {(r, c): (0.95 if c in (3, 4, 5) else 0.05) for r in range(3) for c in range(9)}
    return warehouse, [Agent("R1", (1, 0), (1, 8))], risk


@pytest.mark.parametrize("planner", ["whca_star", "ecbs"])
def test_rolling_replay_proves_risk_deferral_cycles_and_full_trip_completes(planner):
    warehouse, agents, risk = _corridor_field()
    options = {"window_size": 4, "commit_steps": 2, "risk_at": risk.__getitem__,
               "rotate_priority": False, "max_steps": 200}
    deferred = rolling_replay(warehouse, agents, planner=planner, risk_weight=5.0, **options)
    assert deferred["status"] == "cycle" and deferred["sum_of_costs"] is None
    assert deferred["cycle"]["kind"] in ("all_wait", "moved")
    oscillation = rolling_replay(warehouse, agents, planner=planner, risk_weight=5.0,
                                 risk_wait_penalty=1.3, **options)
    assert oscillation["status"] == "cycle"
    safe = rolling_replay(warehouse, agents, planner=planner, risk_weight=1.0, **options)
    assert safe["status"] == "complete" and safe["sum_of_costs"] == 8
    full_trip = rolling_replay(warehouse, agents, planner="ecbs_full_trip", risk_weight=5.0,
                               **options)
    assert full_trip["status"] == "complete"


def _exhaustive_soc(warehouse, agents):
    """Dijkstra over joint positions and 'finished' flags; SOC uses last-arrival times."""
    k = len(agents)
    start = (tuple(a.start for a in agents), tuple(False for _ in agents))
    frontier, best = [(0, start)], {start: 0}
    while frontier:
        cost, (positions, finished) = heapq.heappop(frontier)
        if cost > best[(positions, finished)]:
            continue
        options = []
        for index in range(k):
            if finished[index]:
                options.append([(positions[index], True)])
                continue
            moves = [positions[index], *warehouse.get_neighbors(positions[index])]
            choices = [(m, False) for m in moves]
            choices += [(m, True) for m in moves if m == agents[index].goal]
            options.append(choices)
        if all(finished):
            return cost
        step = sum(not f for f in finished)
        for combination in itertools.product(*options):
            nxt = tuple(c[0] for c in combination)
            if len(set(nxt)) < k or any(nxt[i] == positions[j] and nxt[j] == positions[i]
                                        for i in range(k) for j in range(i + 1, k)):
                continue
            # An agent may declare itself finished only at its goal, and then stays forever.
            state = (nxt, tuple(c[1] for c in combination))
            new_cost = cost + step
            if new_cost < best.get(state, float("inf")):
                best[state] = new_cost
                heapq.heappush(frontier, (new_cost, state))
    return None


def test_cbs_reference_matches_exhaustive_optimum_and_planner_ratio_invariants():
    rng = random.Random(3)
    rows = []
    for index in range(12):
        warehouse = Warehouse(3, 3, {(1, 1)} if index % 2 else set())
        free = [(r, c) for r in range(3) for c in range(3) if warehouse.is_valid((r, c))]
        cells = rng.sample(free, 6)
        agents = [Agent(f"R{i + 1}", cells[i], cells[i + 3]) for i in range(3)]
        exact = _exhaustive_soc(warehouse, agents)
        reference = one_shot(warehouse, agents, "cbs", max_high_level_nodes=20000)
        if exact is None:
            continue
        assert reference["status"] == "complete" and reference["sum_of_costs"] == exact
        for planner, weight in (("ca_star", None), ("ecbs_full_trip", 1.2)):
            result = one_shot(warehouse, agents, planner, ecbs_weight=weight or 1.0,
                              max_high_level_nodes=20000)
            rows.append({"map_name": "toy", "seed": index, "window": 0, "fleet": 3,
                         "planner": planner, "ecbs_weight": weight, **result,
                         "free_flow_lower_bound": 0})
        rows.append({"map_name": "toy", "seed": index, "window": 0, "fleet": 3, "planner": "cbs",
                     "ecbs_weight": None, **reference, "free_flow_lower_bound": 0})
    table, check = e8_tables(rows)
    assert check["ratio_below_one"] == 0 and check["full_trip_bound_exceeded"] == 0
    assert any(r["planner"] == "ecbs_full_trip@1.2" and r["complete_on_cbs_solved"] for r in table)


def test_live_episode_shares_congestion_and_never_commits_collisions():
    config = replace(smoke_config(), max_steps=60, congestion_warmup_steps=3)
    results = []
    for planner, condition in (("ca_star", "no_risk"), ("whca_star", "hmm_risk"),
                               ("ecbs", "oracle_risk")):
        job = _live(config, study="E6", map_name=MAP, scenario=21, seed=9000, fleet=2,
                    planner=planner, condition=condition)
        results.append(live_episode(job, config, ROOT))
    digests = [r["metrics"]["hidden_digests"] for r in results]
    for key in set.intersection(*(set(d) for d in digests)):
        assert len({d[key] for d in digests}) == 1
    for result in results:
        metrics = result["metrics"]
        assert metrics["committed_vertex_collisions"] == metrics["committed_edge_swap_collisions"] == 0
        assert metrics["planner_calls"] <= metrics["ticks"] == len(result["ticks"])
        assert (metrics["sum_of_costs"] is None) == (metrics["status"] != "complete")
        assert metrics["status"] in ("complete", "step_cap")


def test_budget_exhaustion_and_final_gate_are_explicit(tmp_path, monkeypatch):
    manifest = run_study(replace(smoke_config(), budget_seconds=0.05), tmp_path / "tiny",
                         purpose="smoke")
    assert any(job["status"] == "not_run_budget" for job in manifest["jobs"])
    assert (tmp_path / "tiny" / "live.csv").exists()
    # An explicit larger cap on resume finishes the jobs left by the first cap.
    resumed = run_study(replace(smoke_config(), budget_seconds=0.05), tmp_path / "tiny",
                        purpose="smoke", resume=True, budget_seconds=60)
    assert resumed["budget_seconds"] == 60
    assert not any(job["status"] in ("not_run_budget", "pending") for job in resumed["jobs"])
    from mapf_warehouse.experiments import m3_study
    original = m3_study.provenance
    monkeypatch.setattr(m3_study, "provenance", lambda *a: {**original(*a), "source_dirty": True})
    with pytest.raises(ValueError, match="approved local"):
        run_study(smoke_config(), tmp_path / "final", purpose="final")
    assert not (tmp_path / "final").exists()
    monkeypatch.setattr(m3_study, "provenance", lambda *a: {**original(*a), "source_dirty": False})
    with pytest.raises(ValueError, match="committed JSON"):
        run_study(replace(smoke_config(), budget_seconds=24.0), tmp_path / "final", purpose="final")


def test_capped_or_failed_runs_suppress_every_paired_metric():
    def row(scenario, planner, status, blocked):
        return {"study": "E6", "map_name": MAP, "scenario": scenario, "seed": scenario,
                "fleet": 4, "planner": planner, "condition": "no_risk", "status": status,
                "sum_of_costs": 100.0 if status == "complete" else None,
                "blocked_move_attempts": blocked, "planning_seconds_mean": 0.01}
    live = [row(1, "ca_star", "complete", 10), row(2, "ca_star", "complete", 12),
            row(1, "whca_star", "complete", 11), row(2, "whca_star", "step_cap", 400)]
    summary, comparisons = e6_tables(live)
    for record in comparisons:
        if record["reference"] == "ca_star/no_risk" and record["treatment"] == "whca_star/no_risk":
            assert record["status"] == "incomplete_pairs"
            assert [MAP, 2, 2] in record["unusable_units"]
    whca = next(r for r in summary if r["planner"] == "whca_star" and r["scope"] == MAP)
    assert whca["complete"] == 1 and whca["mean_blocked_move_attempts"] == 11


def test_m3_cli_smoke_runs_every_job_kind_and_reports_under_30_seconds(tmp_path):
    started = monotonic()
    output = tmp_path / "cli"
    result = subprocess.run([sys.executable, "-m", "mapf_warehouse.experiments", "m3", "--smoke",
                             "--output", str(output), "--plot"], cwd=ROOT, capture_output=True,
                            text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert {j["parameters"]["kind"] for j in manifest["jobs"]} == {"live", "static", "small"}
    report = json.loads((output / "report" / "report.json").read_text())
    assert report["audit"]["committed_collisions"] == 0
    assert report["audit"]["hidden_digest_mismatches"] == 0
    assert (output / "report" / "fig_m3_e8_suboptimality.png").exists()
    assert summarize_m3(output) == output / "report"
    assert monotonic() - started < 30
