"""Deterministic aisle-segment partitioning for MovingAI warehouse maps."""

from __future__ import annotations

from collections import deque

from mapf_warehouse.models import Position, Warehouse


def _line_runs(
    warehouse: Warehouse,
    *,
    horizontal: bool,
) -> dict[Position, tuple[int, int, int]]:
    """Map passable cells to their maximal straight run (axis, start, end)."""
    runs: dict[Position, tuple[int, int, int]] = {}
    line_count = warehouse.rows if horizontal else warehouse.cols
    line_length = warehouse.cols if horizontal else warehouse.rows
    for line in range(line_count):
        offset = 0
        while offset < line_length:
            position = (line, offset) if horizontal else (offset, line)
            if not warehouse.is_valid(position):
                offset += 1
                continue
            start = offset
            while offset + 1 < line_length:
                next_position = (
                    (line, offset + 1)
                    if horizontal else (offset + 1, line)
                )
                if not warehouse.is_valid(next_position):
                    break
                offset += 1
            end = offset
            run = (line, start, end)
            for cell_offset in range(start, end + 1):
                cell = (
                    (line, cell_offset)
                    if horizontal else (cell_offset, line)
                )
                runs[cell] = run
            offset += 1
    return runs


def validate_aisle_segments(
    warehouse: Warehouse,
    cell_to_segment: dict[Position, str],
) -> None:
    """Require exact passable-cell coverage and connected straight segments."""
    passable = {
        (row, col)
        for row in range(warehouse.rows)
        for col in range(warehouse.cols)
        if warehouse.is_valid((row, col))
    }
    mapped = set(cell_to_segment)
    missing = passable - mapped
    invalid = mapped - passable
    if missing or invalid:
        raise ValueError(
            "Segment mapping must cover every passable cell exactly and no "
            f"obstacles/out-of-map cells (missing={len(missing)}, "
            f"invalid={len(invalid)})."
        )

    groups: dict[str, set[Position]] = {}
    for position, segment_id in cell_to_segment.items():
        if not isinstance(segment_id, str) or not segment_id:
            raise ValueError(f"Invalid segment ID for {position}: {segment_id!r}")
        groups.setdefault(segment_id, set()).add(position)

    for segment_id, cells in groups.items():
        if len(_connected_components(warehouse, cells)) != 1:
            raise ValueError(f"Segment {segment_id!r} is disconnected.")
        rows = {row for row, _ in cells}
        cols = {col for _, col in cells}
        if segment_id.startswith("H-"):
            is_straight = len(rows) == 1
            ordered = sorted(col for _, col in cells)
        elif segment_id.startswith("V-"):
            is_straight = len(cols) == 1
            ordered = sorted(row for row, _ in cells)
        else:
            raise ValueError(f"Segment ID has no axis prefix: {segment_id!r}")
        if not is_straight or ordered != list(range(ordered[0], ordered[-1] + 1)):
            raise ValueError(f"Segment {segment_id!r} is not one straight run.")


def _connected_components(
    warehouse: Warehouse,
    cells: set[Position],
) -> list[set[Position]]:
    unseen = set(cells)
    components: list[set[Position]] = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        component = {start}
        pending = deque([start])
        while pending:
            current = pending.popleft()
            for neighbor in warehouse.get_neighbors(current):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    pending.append(neighbor)
        components.append(component)
    return components


def derive_aisle_segments(warehouse: Warehouse) -> dict[Position, str]:
    """Assign every passable cell to its dominant straight aisle run.

    For each cell, compare the maximal uninterrupted horizontal and vertical
    passable runs containing it. Assign the cell to the longer run; ties go to
    the horizontal run. Each selected run is split at obstacles and at cells
    assigned to the other axis. This resolves junction ownership deterministically
    while matching the long, orthogonal corridors in the proposal maps.
    """
    horizontal_runs = _line_runs(warehouse, horizontal=True)
    vertical_runs = _line_runs(warehouse, horizontal=False)
    horizontal_cells: set[Position] = set()
    vertical_cells: set[Position] = set()
    for position, horizontal_run in horizontal_runs.items():
        vertical_run = vertical_runs[position]
        horizontal_length = horizontal_run[2] - horizontal_run[1] + 1
        vertical_length = vertical_run[2] - vertical_run[1] + 1
        if horizontal_length >= vertical_length:
            horizontal_cells.add(position)
        else:
            vertical_cells.add(position)

    mapping: dict[Position, str] = {}
    for row in range(warehouse.rows):
        col = 0
        while col < warehouse.cols:
            start_position = (row, col)
            if start_position not in horizontal_cells:
                col += 1
                continue
            run = horizontal_runs[start_position]
            start = col
            while (
                col + 1 < warehouse.cols
                and (row, col + 1) in horizontal_cells
                and horizontal_runs[(row, col + 1)] == run
            ):
                col += 1
            end = col
            segment_id = f"H-r{row:03d}-c{start:03d}-{end:03d}"
            for cell_col in range(start, end + 1):
                mapping[(row, cell_col)] = segment_id
            col += 1

    for col in range(warehouse.cols):
        row = 0
        while row < warehouse.rows:
            start_position = (row, col)
            if start_position not in vertical_cells:
                row += 1
                continue
            run = vertical_runs[start_position]
            start = row
            while (
                row + 1 < warehouse.rows
                and (row + 1, col) in vertical_cells
                and vertical_runs[(row + 1, col)] == run
            ):
                row += 1
            end = row
            segment_id = f"V-c{col:03d}-r{start:03d}-{end:03d}"
            for cell_row in range(start, end + 1):
                mapping[(cell_row, col)] = segment_id
            row += 1

    validate_aisle_segments(warehouse, mapping)
    return mapping
