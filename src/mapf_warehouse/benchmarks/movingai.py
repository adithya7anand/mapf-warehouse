"""MovingAI map/scenario loading and seeded instance generation."""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path

from mapf_warehouse.models import Agent, Position, Warehouse

PASSABLE = {".", "G", "S"}
OBSTACLES = {"@", "O", "T", "W"}


def load_map(path: str | Path) -> Warehouse:
    """Load a MovingAI ``.map`` file into a Warehouse."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    try:
        height_i = lines.index(
            next(line for line in lines if line.startswith("height "))
        )
        width_i = lines.index(
            next(line for line in lines if line.startswith("width "))
        )
        rows = int(lines[height_i].split()[1])
        cols = int(lines[width_i].split()[1])
        map_i = next(
            i for i, line in enumerate(lines) if line.strip() == "map"
        )
    except (StopIteration, ValueError, IndexError) as exc:
        raise ValueError(f"Invalid MovingAI map header: {path}") from exc
    grid = lines[map_i + 1 : map_i + 1 + rows]
    if len(grid) != rows or any(len(row) != cols for row in grid):
        raise ValueError("MovingAI map dimensions do not match its header.")
    obstacles: set[Position] = set()
    for r, line in enumerate(grid):
        for c, cell in enumerate(line):
            if cell in OBSTACLES:
                obstacles.add((r, c))
            elif cell not in PASSABLE:
                raise ValueError(f"Unknown MovingAI map symbol {cell!r}.")
    return Warehouse(rows, cols, obstacles)


def load_scenarios(path: str | Path) -> list[dict[str, object]]:
    """Load MovingAI scenario rows; coordinates are converted to (row, col)."""
    records: list[dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("version"):
            continue
        fields = line.split()
        if len(fields) < 9:
            raise ValueError(f"Invalid MovingAI scenario row: {line!r}")
        records.append(
            {
                "bucket": int(fields[0]),
                "map": fields[1],
                "width": int(fields[2]),
                "height": int(fields[3]),
                "start": (int(fields[5]), int(fields[4])),
                "goal": (int(fields[7]), int(fields[6])),
                "optimal_length": float(fields[8]),
            }
        )
    return records


def connected_components(warehouse: Warehouse) -> list[set[Position]]:
    """Return passable connected components, largest first."""
    unseen = {
        (r, c)
        for r in range(warehouse.rows)
        for c in range(warehouse.cols)
        if warehouse.is_valid((r, c))
    }
    components: list[set[Position]] = []
    while unseen:
        start = next(iter(unseen))
        component = {start}
        queue = deque([start])
        unseen.remove(start)
        while queue:
            current = queue.popleft()
            for neighbor in warehouse.get_neighbors(current):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return sorted(components, key=len, reverse=True)


def generate_synthetic_map(
    name: str, seed: int = 0, rows: int = 32, cols: int = 32
) -> Warehouse:
    """Generate random-20%-obstacle or room-style maps deterministically."""
    rng = random.Random(seed)
    if name.startswith("random-"):
        parts = name.split("-")
        rows, cols = int(parts[1]), int(parts[2])
        density = int(parts[3]) / 100 if len(parts) > 3 else 0.20
        best: Warehouse | None = None
        best_component: set[Position] = set()
        for _ in range(20):
            obstacles = {
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if rng.random() < density
            }
            candidate = Warehouse(rows, cols, obstacles)
            component = connected_components(candidate)[0]
            if len(component) > len(best_component):
                best, best_component = candidate, component
        assert best is not None
        return Warehouse(
            rows,
            cols,
            {
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if (r, c) not in best_component
            },
        )
    if name.startswith("room-"):
        parts = name.split("-")
        rows, cols = int(parts[1]), int(parts[1])
        room_size = int(parts[2]) if len(parts) > 2 else 4
        obstacles: set[Position] = set()
        for r in range(rows):
            for c in range(cols):
                if (
                    r % room_size == room_size - 1
                    and c % room_size != room_size // 2
                ):
                    obstacles.add((r, c))
                if (
                    c % room_size == room_size - 1
                    and r % room_size != room_size // 2
                ):
                    obstacles.add((r, c))
        return Warehouse(rows, cols, obstacles)
    raise ValueError(f"No built-in synthetic generator for map {name!r}.")


def generate_instances(
    warehouse: Warehouse,
    n_agents: int,
    instances: int,
    seed: int,
    *,
    name_prefix: str = "R",
) -> list[list[Agent]]:
    """Generate reproducible instances with unique starts/goals.

    All sampled positions belong to the same connected component.
    """
    if n_agents < 1 or instances < 1:
        raise ValueError("n_agents and instances must be positive.")
    components = connected_components(warehouse)
    component = components[0]
    if len(component) < 2 * n_agents:
        raise ValueError(
            f"Largest connected component has {len(component)} cells; "
            f"{2 * n_agents} are needed for unique starts and goals."
        )
    output: list[list[Agent]] = []
    rng = random.Random(seed)
    cells = sorted(component)
    for _ in range(instances):
        chosen = rng.sample(cells, 2 * n_agents)
        starts, goals = chosen[:n_agents], chosen[n_agents:]
        output.append(
            [
                Agent(f"{name_prefix}{i + 1}", starts[i], goals[i])
                for i in range(n_agents)
            ]
        )
    return output


def agents_from_scenarios(
    rows: list[dict[str, object]],
    n_agents: int,
    seed: int = 0,
    warehouse: Warehouse | None = None,
) -> list[Agent]:
    """Select unique start/goal pairs, optionally validating connectivity."""
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    components = connected_components(warehouse) if warehouse else []
    component_by_cell = {
        cell: index
        for index, component in enumerate(components)
        for cell in component
    }
    agents: list[Agent] = []
    starts: set[Position] = set()
    goals: set[Position] = set()
    for row in shuffled:
        start = row["start"]
        goal = row["goal"]
        assert isinstance(start, tuple) and isinstance(goal, tuple)
        if warehouse and (
            not warehouse.is_valid(start)
            or not warehouse.is_valid(goal)
            or component_by_cell.get(start) != component_by_cell.get(goal)
        ):
            continue
        if start in starts or goal in goals:
            continue
        starts.add(start)
        goals.add(goal)
        agents.append(Agent(f"R{len(agents) + 1}", start, goal))
        if len(agents) == n_agents:
            return agents
    raise ValueError(
        "Scenario file lacks enough unique connected start/goals."
    )
