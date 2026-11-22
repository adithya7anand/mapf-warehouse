"""Seeded Poisson arrivals for warehouse pickup-and-delivery tasks."""

from dataclasses import dataclass

import numpy as np

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.models import Position, Warehouse


@dataclass(frozen=True)
class PickupDeliveryTask:
    """One pickup-and-delivery job, identified by its arrival sequence."""

    task_id: str
    pickup: Position
    delivery: Position
    arrival_tick: int


class PoissonTaskGenerator:
    """Generate reproducible task batches with feasible endpoints.

    Each task samples a distinct pickup and delivery cell from one connected
    component, so every generated task has a valid route.
    """

    def __init__(
        self,
        warehouse: Warehouse,
        arrival_rate: float,
        seed: int | None = None,
    ) -> None:
        if not np.isfinite(arrival_rate) or arrival_rate < 0:
            raise ValueError("arrival_rate must be finite and non-negative")
        self.warehouse = warehouse
        self.arrival_rate = float(arrival_rate)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._components = self._find_components()
        self._eligible_components = [
            cells for cells in self._components if len(cells) >= 2
        ]
        self._component_weights = np.asarray(
            [len(cells) * (len(cells) - 1) for cells in self._eligible_components],
            dtype=float,
        )
        if arrival_rate > 0 and not self._eligible_components:
            raise ValueError(
                "warehouse needs at least two mutually reachable cells"
            )
        if self._component_weights.size:
            self._component_weights /= self._component_weights.sum()
        self._next_task_number = 0

    def _find_components(self) -> list[list[Position]]:
        remaining = {
            (row, col)
            for row in range(self.warehouse.rows)
            for col in range(self.warehouse.cols)
            if self.warehouse.is_valid((row, col))
        }
        components: list[list[Position]] = []
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            component = [start]
            frontier = [start]
            while frontier:
                position = frontier.pop()
                for neighbor in self.warehouse.get_neighbors(position):
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        frontier.append(neighbor)
            components.append(sorted(component))
        return components

    def generate(self, arrival_tick: int) -> list[PickupDeliveryTask]:
        """Sample one Poisson arrival batch for ``arrival_tick``."""
        if arrival_tick < 0:
            raise ValueError("arrival_tick cannot be negative")
        count = int(self._rng.poisson(self.arrival_rate))
        tasks: list[PickupDeliveryTask] = []
        for _ in range(count):
            component_index = int(
                self._rng.choice(
                    len(self._eligible_components), p=self._component_weights
                )
            )
            cells = self._eligible_components[component_index]
            pair = self._rng.choice(len(cells), size=2, replace=False)
            pickup = cells[int(pair[0])]
            delivery = cells[int(pair[1])]
            # Component membership guarantees a route; keep this assertion at
            # the generator boundary so invalid map assumptions fail loudly.
            if astar(self.warehouse, pickup, delivery) is None:
                raise RuntimeError("sampled task endpoints are not connected")
            tasks.append(
                PickupDeliveryTask(
                    task_id=f"task-{self._next_task_number:08d}",
                    pickup=pickup,
                    delivery=delivery,
                    arrival_tick=arrival_tick,
                )
            )
            self._next_task_number += 1
        return tasks

    def reset(self, seed: int | None = None) -> None:
        """Restart the random stream and task IDs for deterministic replay."""
        if seed is not None:
            self.seed = seed
        self._rng = np.random.default_rng(self.seed)
        self._next_task_number = 0
