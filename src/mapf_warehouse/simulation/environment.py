"""Simulation environment connecting synthetic observations to HMM risk."""

from collections.abc import Hashable, Mapping, Sequence

from mapf_warehouse.integration.risk_map import RiskMap
from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.hmm import HMMModel
from mapf_warehouse.simulation.congestion_generator import CongestionGenerator
from mapf_warehouse.simulation.random_seeds import derive_seed


class SimulationEnvironment:
    """Advance synthetic congestion across a grid.

    ``model`` generates hidden states and observations. ``risk_model`` optionally
    supplies a separate model to the estimator; when omitted, both use the same
    model.
    """

    def __init__(
        self,
        warehouse: Warehouse,
        seed: int | None = None,
        missing_probability: float = 0.0,
        model: HMMModel | None = None,
        risk_model: HMMModel | None = None,
        cell_to_segment: Mapping[Position, Hashable] | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.seed = seed
        self.cell_to_segment = dict(cell_to_segment or {})
        self._segment_cells: dict[Hashable, list[Position]] = {}
        for row in range(warehouse.rows):
            for col in range(warehouse.cols):
                position = (row, col)
                if warehouse.is_valid(position):
                    self._segment_cells.setdefault(self._segment_key(position), []).append(position)

        self.congestion_generator = CongestionGenerator(
            model=model,
            seed=derive_seed(seed, "congestion"),
            missing_probability=missing_probability,
            cell_to_segment=self.cell_to_segment,
        )
        self.risk_map = RiskMap(
            warehouse,
            model=risk_model if risk_model is not None else model,
            cell_to_segment=self.cell_to_segment,
        )

        self.step_number = 0
        self.last_observations: dict[Position, str | None] = {}
        self.last_hidden_states: dict[Position, str] = {}
        self.last_reporters: dict[Hashable, str | None] = {}

    def hidden_state_at(self, position: Position) -> str:
        """Expose ground truth to simulator execution and evaluation only."""
        return self.congestion_generator.hidden_state_at(position)

    def _segment_key(self, position: Position) -> Hashable:
        """Return the segment ID or the cell position for legacy behavior."""
        return self.cell_to_segment.get(position, position)

    def step(
        self,
        robot_positions: Mapping[str, Position] | Sequence[Position] | None = None,
    ) -> dict[Position, float]:
        """Advance each segment once and filter available robot-proximity reports.

        Supplying robot positions enables sparse sensing. ``None`` preserves the
        dense synthetic-sensor mode for existing standalone M1 experiments; an
        empty collection explicitly means that no report is available.
        """
        robots = (
            None if robot_positions is None
            else dict(robot_positions) if isinstance(robot_positions, Mapping)
            else {f"robot_{i:06d}": pos for i, pos in enumerate(robot_positions)}
        )
        observations: dict[Position, str | None] = {}
        hidden_states: dict[Position, str] = {}
        reporters: dict[Hashable, str | None] = {}

        for segment_key, cells in self._segment_cells.items():
            representative = cells[0]
            hidden_state = self.congestion_generator.advance(representative)
            if robots is None:
                reporter = "dense_sensor"
            else:
                eligible = []
                for robot_id, robot_pos in robots.items():
                    distance = min(
                        abs(robot_pos[0] - cell[0]) + abs(robot_pos[1] - cell[1])
                        for cell in cells
                    )
                    if distance <= 1:
                        eligible.append((distance, robot_id))
                eligible.sort()
                reporter = eligible[0][1] if eligible else None
            observation = (
                self.congestion_generator.report(representative)
                if reporter is not None else None
            )
            reporters[segment_key] = reporter
            self.risk_map.update(representative, observation)

            # Expose the shared reading and state at every member cell.
            for position in cells:
                observations[position] = observation
                hidden_states[position] = hidden_state

        self.last_observations = observations
        self.last_hidden_states = hidden_states
        self.last_reporters = reporters
        self.step_number += 1
        return self.risk_map.snapshot()

    def reset(self, seed: int | None = None) -> None:
        """Reset filters and replay congestion streams from the selected seed."""
        if seed is not None:
            self.seed = seed
        self.congestion_generator.reset(derive_seed(self.seed, "congestion"))
        self.risk_map.reset()
        self.step_number = 0
        self.last_observations = {}
        self.last_hidden_states = {}
        self.last_reporters = {}
