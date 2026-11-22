import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.models import Agent, Warehouse


def plot_warehouse(warehouse: Warehouse, agents: list[Agent]) -> None:
    """Draw the warehouse, obstacles, robot paths, starts, and goals."""
    _, ax = plt.subplots(figsize=(10, 7))

    ax.set_xlim(-0.5, warehouse.cols - 0.5)
    ax.set_ylim(warehouse.rows - 0.5, -0.5)
    ax.set_xticks(range(warehouse.cols))
    ax.set_yticks(range(warehouse.rows))
    ax.set_xticks([x - 0.5 for x in range(warehouse.cols + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(warehouse.rows + 1)], minor=True)
    ax.grid(which="minor", color="lightgray", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row, col in warehouse.obstacles:
        ax.add_patch(
            Rectangle(
                (col - 0.5, row - 0.5),
                1,
                1,
                facecolor="dimgray",
                edgecolor="black",
            )
        )

    colors = ["tab:blue", "tab:orange", "tab:green"]

    for index, agent in enumerate(agents):
        color = colors[index % len(colors)]
        path = astar(warehouse, agent.start, agent.goal)

        if path is None:
            print(f"{agent.agent_id}: no path found")
            continue

        path_rows = [position[0] for position in path]
        path_cols = [position[1] for position in path]

        ax.plot(
            path_cols,
            path_rows,
            color=color,
            linewidth=2.5,
            alpha=0.8,
            zorder=2,
        )

        start_row, start_col = agent.start
        goal_row, goal_col = agent.goal

        ax.scatter(start_col, start_row, s=180, color=color, marker="o", zorder=3)
        ax.scatter(goal_col, goal_row, s=220, color=color, marker="*", zorder=3)
        ax.text(
            start_col,
            start_row,
            agent.agent_id,
            color="white",
            ha="center",
            va="center",
            fontsize=8,
            zorder=4,
        )

        print(f"{agent.agent_id}: path length = {len(path) - 1} moves")

    legend_items = [
        Patch(facecolor="dimgray", edgecolor="black", label="Obstacle"),
        Patch(facecolor="white", edgecolor="gray", label="Circle = Start"),
        Patch(facecolor="white", edgecolor="gray", label="Star = Goal"),
    ]

    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
    )
    ax.set_title("MAPF Warehouse - Individual A* Paths")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    plt.tight_layout()
    plt.show()
