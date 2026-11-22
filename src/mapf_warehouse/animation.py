import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Patch, Rectangle

from mapf_warehouse.algorithms.astar import astar
from mapf_warehouse.algorithms.cbs import cbs
from mapf_warehouse.algorithms.conflicts import detect_conflicts
from mapf_warehouse.algorithms.ecbs import ecbs
from mapf_warehouse.algorithms.pbs import pbs
from mapf_warehouse.algorithms.prioritized_planning import prioritized_planning
from mapf_warehouse.algorithms.whca_star import whca_star
from mapf_warehouse.models import Agent, Position, Warehouse


def animate_warehouse(
    warehouse: Warehouse,
    agents: list[Agent],
    interval: int = 700,
    planning_mode: str = "astar",
) -> None:
    """Animate warehouse robots using independent A* or prioritized planning.

    ``astar`` plans each robot independently and may show conflicts.
    ``prioritized`` plans robots in list order while avoiding earlier paths.
    """
    if not agents:
        raise ValueError("At least one agent is required.")
    if planning_mode not in {
        "astar",
        "prioritized",
        "cbs",
        "ecbs",
        "pbs",
        "whca_star",
    }:
        raise ValueError(
            "planning_mode must be 'astar', 'prioritized', 'cbs', "
            "'ecbs', 'pbs', or 'whca_star'."
        )

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if planning_mode == "astar":
        path_map = {}
        for agent in agents:
            path = astar(warehouse, agent.start, agent.goal)
            if path is None:
                raise ValueError(f"No path found for agent {agent.agent_id}")
            path_map[agent.agent_id] = path

    elif planning_mode == "prioritized":
        planned_paths = prioritized_planning(warehouse, agents)
        if planned_paths is None:
            print(
                "Prioritized planning found no solution for this agent order. "
                "Try a different priority order."
            )
            return
        path_map = planned_paths

    elif planning_mode == "cbs":
        planned_paths = cbs(warehouse, agents)

        if planned_paths is None:
            print("CBS found no conflict-free solution.")
            return

        path_map = planned_paths



    elif planning_mode == "pbs":

        planned_paths = pbs(warehouse, agents)

        if planned_paths is None:
            print("PBS found no conflict-free solution.")

            return

        path_map = planned_paths


    elif planning_mode == "whca_star":

        planned_paths = whca_star(warehouse, agents, window_size=10)

        if planned_paths is None:
            print("WHCA* found no conflict-free solution.")

            return

        path_map = planned_paths


    else:  # ECBS

        planned_paths = ecbs(warehouse, agents, weight=1.5)

        if planned_paths is None:
            print("ECBS found no conflict-free solution.")

            return

        path_map = planned_paths

    paths = [path_map[agent.agent_id] for agent in agents]
    max_steps = max(len(path) for path in paths)
    conflicts = detect_conflicts(path_map)

    print(f"\nPlanning mode: {planning_mode}")
    print(f"Total conflicts detected: {len(conflicts)}")
    for conflict in conflicts:
        if conflict.conflict_type == "vertex":
            print(
                f"  Vertex conflict at time {conflict.timestep}: "
                f"{conflict.agent1} and {conflict.agent2} "
                f"share cell {conflict.position}"
            )
        else:
            print(
                f"  Edge-swap conflict at time {conflict.timestep}: "
                f"{conflict.agent1} and {conflict.agent2} "
                "exchange positions"
            )

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.subplots_adjust(top=0.82, bottom=0.17)
    status_panel = fig.text(
        0.5,
        0.94,
        "",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "gray",
        },
    )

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

    for agent, path, color in zip(agents, paths, colors * len(agents)):
        rows = [position[0] for position in path]
        cols = [position[1] for position in path]
        ax.plot(
            cols,
            rows,
            linestyle="--",
            color=color,
            alpha=0.35,
            linewidth=1.8,
            zorder=1,
        )
        goal_row, goal_col = agent.goal
        ax.scatter(
            goal_col,
            goal_row,
            s=220,
            color=color,
            marker="*",
            zorder=3,
        )

    robots = []
    labels = []
    trails = []
    for agent, color in zip(agents, colors * len(agents)):
        start_row, start_col = agent.start
        (robot,) = ax.plot(
            [start_col],
            [start_row],
            marker="o",
            markersize=13,
            color=color,
            linestyle="None",
            zorder=5,
        )
        label = ax.text(
            start_col + 0.12,
            start_row - 0.15,
            agent.agent_id,
            color=color,
            fontsize=9,
            fontweight="bold",
            zorder=6,
        )
        (trail,) = ax.plot([], [], color=color, linewidth=3, alpha=0.9, zorder=4)
        robots.append(robot)
        labels.append(label)
        trails.append(trail)

    conflict_marker = ax.scatter(
        [], [], s=500, facecolors="none", edgecolors="red", linewidths=3, zorder=8
    )
    (conflict_line,) = ax.plot(
        [], [], color="red", linewidth=4, marker="x", markersize=12, zorder=9
    )

    ax.legend(
        handles=[
            Patch(facecolor="dimgray", edgecolor="black", label="Obstacle"),
            Patch(facecolor="white", edgecolor="gray", label="Star = Goal"),
            Patch(
                facecolor="white",
                edgecolor="gray",
                label="Dashed line = Planned path",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=3,
    )

    def position_at(agent_id: str, timestep: int) -> Position:
        path = path_map[agent_id]
        return path[min(timestep, len(path) - 1)]

    def update(frame: int):
        completed = 0
        for path, robot, label, trail in zip(paths, robots, labels, trails):
            step = min(frame, len(path) - 1)
            visited = path[: step + 1]
            row, col = visited[-1]
            robot.set_data([col], [row])
            label.set_position((col + 0.12, row - 0.15))
            trail.set_data(
                [position[1] for position in visited],
                [position[0] for position in visited],
            )
            if step == len(path) - 1:
                completed += 1

        current_conflicts = [
            conflict for conflict in conflicts if conflict.timestep == frame
        ]
        highlighted_cells = []
        edge_x = []
        edge_y = []
        for conflict in current_conflicts:
            if conflict.conflict_type == "vertex":
                if conflict.position is not None:
                    row, col = conflict.position
                    highlighted_cells.append((col, row))
            else:
                first = position_at(conflict.agent1, frame)
                second = position_at(conflict.agent2, frame)
                highlighted_cells.extend([(first[1], first[0]), (second[1], second[0])])
                edge_x.extend([first[1], second[1], None])
                edge_y.extend([first[0], second[0], None])

        conflict_marker.set_offsets(np.asarray(highlighted_cells).reshape((-1, 2)))
        conflict_line.set_data(edge_x, edge_y)

        if current_conflicts:
            vertex_count = sum(
                conflict.conflict_type == "vertex" for conflict in current_conflicts
            )
            edge_count = len(current_conflicts) - vertex_count
            status_panel.set_text(
                f"{planning_mode.upper()} | TIME STEP {frame} | "
                f"CONFLICTS: {len(current_conflicts)} "
                f"(Vertex: {vertex_count}, Edge-swap: {edge_count})"
            )
            status_panel.set_color("red")
            status_panel.get_bbox_patch().set_edgecolor("red")
            status_panel.get_bbox_patch().set_facecolor("#ffe6e6")
        else:
            status_panel.set_text(
                f"{planning_mode.upper()} | TIME STEP {frame} | "
                "No conflicts at this time step"
            )
            status_panel.set_color("darkgreen")
            status_panel.get_bbox_patch().set_edgecolor("green")
            status_panel.get_bbox_patch().set_facecolor("#e6ffe6")

        if completed == len(agents):
            ax.set_title(
                f"{planning_mode.upper()} - All robots reached their goals "
                f"(time step {frame})",
                pad=14,
            )
        else:
            ax.set_title(f"{planning_mode.upper()} - Time Step {frame}", pad=14)
        return robots + labels + trails + [conflict_marker, conflict_line, status_panel]

    animation = FuncAnimation(
        fig,
        update,
        frames=max_steps,
        interval=interval,
        repeat=False,
        blit=False,
    )
    # Keep the animation object alive while the window is open.
    fig._warehouse_animation = animation
    plt.show()
