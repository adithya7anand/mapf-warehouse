"""Segment-level congestion estimates projected onto warehouse cells.

A caller may provide an explicit cell-to-segment mapping. Cells in the same
segment share one HMM belief; the resulting segment risk is exposed at each
member cell. When no mapping is supplied, each cell remains its own segment
for backward compatibility.
"""

from collections.abc import Hashable, Mapping

from mapf_warehouse.models.warehouse import Position, Warehouse
from mapf_warehouse.probabilistic.filter import HMMFilter
from mapf_warehouse.probabilistic.hmm import HMMModel, default_hmm_model


class RiskMap:
    """Track one HMM filter per aisle segment and expose risk per cell."""

    def __init__(
        self,
        warehouse: Warehouse,
        model: HMMModel | None = None,
        cell_to_segment: Mapping[Position, Hashable] | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.model = model if model is not None else default_hmm_model()
        self.cell_to_segment: dict[Position, Hashable] = {}
        self._segment_cells: dict[Hashable, set[Position]] = {}
        self._filters: dict[Hashable, HMMFilter] = {}
        self._tracked_cells: set[Position] = set()

        if cell_to_segment is None:
            # Legacy semantics: each valid cell is an independent segment.
            for row in range(warehouse.rows):
                for col in range(warehouse.cols):
                    position = (row, col)
                    if warehouse.is_valid(position):
                        self._register_cell(position, position)
        else:
            for position, segment_id in cell_to_segment.items():
                if not warehouse.is_valid(position):
                    raise ValueError(f"Invalid warehouse position: {position}")
                if segment_id is None:
                    raise ValueError(f"Segment ID cannot be None for {position}")
                self._register_cell(position, segment_id)

    def _register_cell(self, position: Position, segment_id: Hashable) -> None:
        try:
            hash(segment_id)
        except TypeError as exc:
            raise ValueError("Segment IDs must be hashable") from exc
        self.cell_to_segment[position] = segment_id
        self._segment_cells.setdefault(segment_id, set()).add(position)

    def _segment_for(self, position: Position) -> Hashable:
        if not self.warehouse.is_valid(position):
            raise ValueError(f"Invalid warehouse position: {position}")
        # Unmapped valid cells retain independent-cell behavior.
        return self.cell_to_segment.get(position, position)

    def _filter_for(self, position: Position) -> HMMFilter:
        segment_id = self._segment_for(position)
        if segment_id not in self._filters:
            self._filters[segment_id] = HMMFilter(self.model)
        return self._filters[segment_id]

    def update(self, position: Position, observation: str | None) -> dict[str, float]:
        """Update the cell's shared segment belief; None means missing report."""
        cell_filter = self._filter_for(position)
        cell_filter.update(observation)
        segment_id = self._segment_for(position)
        self._tracked_cells.update(self._segment_cells.get(segment_id, {position}))
        return cell_filter.risk_map()

    def probabilities_at(self, position: Position) -> dict[str, float]:
        """Return the hidden-state probabilities for the cell's segment."""
        return self._filter_for(position).probabilities()

    def risk(self, position: Position) -> float:
        """Return P(CONGESTED) + P(BLOCKED) for the cell's segment."""
        probabilities = self.probabilities_at(position)
        return probabilities.get("CONGESTED", 0.0) + probabilities.get("BLOCKED", 0.0)

    def snapshot(self) -> dict[Position, float]:
        """Return cell risks for all cells in segments that have been updated."""
        return {position: self.risk(position) for position in self._tracked_cells}

    def reset(self, position: Position | None = None) -> None:
        """Reset a segment, or all filters, to the model's initial belief."""
        if position is None:
            self._filters.clear()
            self._tracked_cells.clear()
            return
        segment_id = self._segment_for(position)
        self._filters.pop(segment_id, None)
        self._tracked_cells.difference_update(self._segment_cells.get(segment_id, {position}))
