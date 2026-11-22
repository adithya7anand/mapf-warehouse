from dataclasses import dataclass

Position = tuple[int, int]


@dataclass
class Warehouse:
    """A grid-based warehouse for multi-agent pathfinding."""

    rows: int
    cols: int
    obstacles: set[Position]

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Warehouse dimensions must be positive.")

        for row, col in self.obstacles:
            if not (0 <= row < self.rows and 0 <= col < self.cols):
                raise ValueError(
                    f"Obstacle position {(row, col)} is outside the warehouse."
                )

    def is_valid(self, position: Position) -> bool:
        """Return True if a position is inside the grid and not blocked."""
        row, col = position

        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and position not in self.obstacles
        )

    def get_neighbors(self, position: Position) -> list[Position]:
        """Return valid cells reachable in one orthogonal move."""
        if not self.is_valid(position):
            raise ValueError(f"Invalid warehouse position: {position}")

        row, col = position

        candidates = [
            (row - 1, col),  # Up
            (row + 1, col),  # Down
            (row, col - 1),  # Left
            (row, col + 1),  # Right
        ]

        return [cell for cell in candidates if self.is_valid(cell)]
