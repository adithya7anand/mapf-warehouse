"""Tests for MovingAI parsing and reproducible synthetic instances."""

from pathlib import Path

import pytest

from mapf_warehouse.benchmarks.movingai import (
    generate_instances,
    generate_synthetic_map,
    load_map,
    load_scenarios,
)
from mapf_warehouse.models import Warehouse


def test_load_map_inline_fixture(tmp_path: Path) -> None:
    path = tmp_path / "tiny.map"
    path.write_text(
        "type octile\nheight 3\nwidth 4\nmap\n.GS@\n.O.T\nW...\n",
        encoding="utf-8",
    )
    warehouse = load_map(path)
    assert (warehouse.rows, warehouse.cols) == (3, 4)
    assert warehouse.obstacles == {(0, 3), (1, 1), (1, 3), (2, 0)}
    assert warehouse.is_valid((0, 1))


def test_load_scenarios_converts_xy_to_row_column(tmp_path: Path) -> None:
    path = tmp_path / "tiny.scen"
    path.write_text(
        "version 1\n0 tiny.map 4 3 1 0 3 2 4.0\n",
        encoding="utf-8",
    )
    rows = load_scenarios(path)
    assert rows[0]["start"] == (0, 1)
    assert rows[0]["goal"] == (2, 3)
    assert rows[0]["optimal_length"] == 4.0


def test_map_loader_rejects_dimension_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "bad.map"
    path.write_text(
        "type octile\nheight 2\nwidth 2\nmap\n..\n.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dimensions"):
        load_map(path)


def test_instance_generator_unique_connected_and_deterministic() -> None:
    warehouse = Warehouse(6, 7, {(2, c) for c in range(1, 6)})
    first = generate_instances(warehouse, 4, 3, seed=123)
    second = generate_instances(warehouse, 4, 3, seed=123)
    assert first == second
    for agents in first:
        starts = [agent.start for agent in agents]
        goals = [agent.goal for agent in agents]
        assert len(starts) == len(set(starts))
        assert len(goals) == len(set(goals))
        assert all(warehouse.is_valid(pos) for pos in starts + goals)
        # Every generated start and goal belongs to the same component.
        for agent in agents:
            seen = {agent.start}
            frontier = [agent.start]
            while frontier:
                for nxt in warehouse.get_neighbors(frontier.pop()):
                    if nxt not in seen:
                        seen.add(nxt)
                        frontier.append(nxt)
            assert agent.goal in seen


def test_synthetic_map_generators_have_expected_dimensions() -> None:
    random_map = generate_synthetic_map("random-32-32-20", seed=42)
    room_map = generate_synthetic_map("room-32-32-4", seed=42)
    assert (random_map.rows, random_map.cols) == (32, 32)
    assert (room_map.rows, room_map.cols) == (32, 32)


def test_instance_generator_rejects_too_many_agents() -> None:
    warehouse = Warehouse(2, 2, set())
    with pytest.raises(ValueError, match="Largest connected component"):
        generate_instances(warehouse, 3, 1, seed=1)


def test_wilson_interval_known_value() -> None:
    from mapf_warehouse.benchmarks.statistics import wilson_interval

    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=0.0001)
    assert high == pytest.approx(0.7634, abs=0.0001)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_scenario_selection_unique_and_connected() -> None:
    from mapf_warehouse.benchmarks.movingai import agents_from_scenarios

    warehouse = Warehouse(3, 4, {(1, 1), (1, 2)})
    rows = [
        {
            "start": start, "goal": goal,
            "optimal_length": 1.0, "bucket": 0,
            "map": "tiny.map", "width": 4, "height": 3,
        }
        for start, goal in [
            ((0, 0), (0, 1)), ((0, 2), (0, 3)),
            ((2, 0), (2, 1)), ((2, 2), (2, 3)),
            ((0, 0), (2, 1)),
        ]
    ]
    agents = agents_from_scenarios(rows, 3, seed=7, warehouse=warehouse)
    assert len({a.start for a in agents}) == 3
    assert len({a.goal for a in agents}) == 3
    for agent in agents:
        seen = {agent.start}
        queue = [agent.start]
        while queue:
            for neighbor in warehouse.get_neighbors(queue.pop()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        assert agent.goal in seen
