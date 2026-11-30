"""Plot authored place regions and separate physical/visual edge semantics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from uirs.research.layered_map import LayeredMap


def plot_place_graphs(place_map: LayeredMap, visual_name: str, output: Path) -> None:
    """Draw an XY authoring plan in metres, with observation counts per place.

    Solid blue links are observed traversals. Dashed orange arcs are visual
    similarity and do not imply that the robot can move between places.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    visual = place_map.visual_graph(visual_name)
    ids = place_map.place_ids
    centers = {}
    counts = Counter(row["place"] for row in place_map.observations)
    fig, axis = plt.subplots(figsize=(9, 5))
    for place in place_map.places:
        left, bottom, right, top = place["bounds_xy"]
        x, y = place["center_xy"]
        centers[place["id"]] = (x, y)
        axis.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                 edgecolor="0.5", facecolor="0.9", alpha=0.4))
        axis.text(x, y + 0.35, place["id"], ha="center", weight="bold",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        axis.text(x, y + 0.17, f"{counts[place['id']]} RGB", ha="center", fontsize=9,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    for edge in place_map.physical_graph.edges:
        a, b = centers[edge["source"]], centers[edge["target"]]
        axis.plot((a[0], b[0]), (a[1], b[1]), color="#2563a6", linewidth=3,
                  zorder=2)
        axis.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.26,
                  f"{edge['length_m']:.2f} m", color="#1e497c", ha="center",
                  fontsize=8)
    for i, first in enumerate(ids):
        for j in range(i + 1, len(ids)):
            if visual[i][j] <= 0:
                continue
            axis.add_patch(FancyArrowPatch(
                centers[first], centers[ids[j]], arrowstyle="-",
                connectionstyle="arc3,rad=0.25", linestyle="--",
                color="#d97706", linewidth=1.8, zorder=3,
            ))
    axis.plot([], [], color="#2563a6", linewidth=3, label="observed traversal")
    axis.plot([], [], color="#d97706", linestyle="--", label=f"visual: {visual_name}")
    axis.legend(loc="upper left")
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("world x, m")
    axis.set_ylabel("world y, m")
    axis.set_title("Small House place graph layers (authored regions)")
    axis.grid(alpha=0.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
