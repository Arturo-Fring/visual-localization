#!/usr/bin/env python3
"""Построить статические рисунки по сохранённым последовательностям, графам и оценкам."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json, hash_file


def draw_geometry(ax, geometry) -> None:
    if geometry.geom_type == "Polygon":
        x, y = geometry.exterior.xy
        ax.fill(x, y, color="#7c8795", alpha=0.35, linewidth=0.3)
        for ring in geometry.interiors:
            ax.fill(*ring.xy, color="white")
    elif geometry.geom_type in ("LineString", "LinearRing"):
        ax.plot(*geometry.xy, color="#7c8795", linewidth=0.5)
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            draw_geometry(ax, part)


def floor(ax, collision: dict, topology: dict) -> None:
    for obstacle in collision["obstacles"]:
        draw_geometry(ax, shape(obstacle["raw"]))
    for area in topology["areas"]:
        x0, y0, x1, y1 = area["bounds_xy"]
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                color="#658ca3",
                linewidth=0.6,
                linestyle=":",
            )
        )
        ax.text(
            *area["center_xy"],
            area["id"],
            fontsize=8,
            ha="center",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
        )
    ax.set(xlim=(-5, 5.3), ylim=(-3.4, 1.7), xlabel="world x [m]", ylabel="world y [m]")
    ax.set_aspect("equal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--collision", type=Path, required=True)
    parser.add_argument("--footprint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    read = lambda p: json.loads(p.read_text())
    topology = read(args.dataset / "map.json")
    collision = read(args.collision)
    nodes = [area["id"] for area in topology["areas"]]
    centers = np.array([area["center_xy"] for area in topology["areas"]])
    optical = np.array(read(args.footprint)["camera_optical_from_base_footprint"])
    observations = {
        s: read(args.dataset / f"{s}.json")["frames"]
        for s in ("reference", "validation", "query")
    }
    truth = {
        s: read(args.dataset / f"evaluation/{s}.json")["labels"] for s in observations
    }
    predictions = read(args.results / "all-visual0.90-query-predictions.json")
    graphs = read(args.results / "all-visual0.90-graphs.json")
    fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=True)
    floor(ax, collision, topology)
    for edge in topology['physical_edges']:
        a, b = nodes.index(edge['source']), nodes.index(edge['target'])
        ax.plot(centers[[a, b], 0], centers[[a, b], 1], color='#873f93', linewidth=2)
    ax.set(xlim=(-10, 7), ylim=(-7, 6), title='Small House: current four-place graph within full collision plan')
    fig.savefig(args.output/'full-house-context.png', dpi=150)
    plt.close(fig)
    camera_poses = {}
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)
    for ax, (split, rows) in zip(axes, truth.items()):
        floor(ax, collision, topology)
        xy = np.array([[row["x"], row["y"]] for row in rows])
        yaw = np.array([row["yaw"] for row in rows])
        camera = xy + np.column_stack(
            (
                np.cos(yaw) * optical[0, 3] - np.sin(yaw) * optical[1, 3],
                np.sin(yaw) * optical[0, 3] + np.cos(yaw) * optical[1, 3],
            )
        )
        direction = np.column_stack(
            (
                np.cos(yaw) * optical[0, 2] - np.sin(yaw) * optical[1, 2],
                np.sin(yaw) * optical[0, 2] + np.cos(yaw) * optical[1, 2],
            )
        )
        camera_poses[split] = [
            {
                "id": row["id"],
                "camera_xy": p.tolist(),
                "optical_z_xy": v.tolist(),
                "height_relative_base_footprint": float(optical[2, 3]),
            }
            for row, p, v in zip(rows, camera, direction)
        ]
        ax.plot(*xy.T, label="base ground truth", color="#12866b", lw=1.5)
        ax.quiver(
            camera[::8, 0],
            camera[::8, 1],
            direction[::8, 0],
            direction[::8, 1],
            angles="xy",
            scale_units="xy",
            scale=3,
            color="#b34738",
            width=0.004,
            label="camera optical direction",
        )
        ax.scatter(*xy[0], marker="*", s=100, color="black", label="start")
        ax.set_title(
            f"{split}: {len(rows)} observations; camera poses from evaluation only"
        )
        ax.legend(loc="lower left", fontsize=8)
    fig.savefig(args.output / "routes-cameras.png", dpi=150)
    plt.close(fig)
    write_json(args.output / "camera-poses-evaluation-only.json", camera_poses)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ["physical_lengths_m", "visual_adjacency"],
        [
            "Physical transitions: collision + traversal evidence",
            "Visual links: reference cosine >= 0.90",
        ],
    ):
        floor(ax, collision, topology)
        adjacency = np.array(graphs[key])
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if adjacency[i, j] > 0:
                    ax.plot(
                        centers[[i, j], 0], centers[[i, j], 1], color="#873f93", lw=2
                    )
        ax.scatter(*centers.T, color="#873f93", s=50)
        ax.set_title(title)
    fig.suptitle("Graph edges are schematic links; use certified polylines for driving")
    fig.savefig(args.output / "graphs-on-floor.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    for ax, method in zip(axes, ["image", "physical_odometry"]):
        floor(ax, collision, topology)
        xy = np.array([[r["x"], r["y"]] for r in truth["query"]])
        ax.plot(*xy.T, color="#12866b", label="GT base trajectory")
        ids = predictions[method]["prediction"]
        estimated = np.array(
            [centers[nodes.index(n)] if n in nodes else [np.nan, np.nan] for n in ids]
        )
        ax.plot(
            *estimated.T,
            "o-",
            color="#c44848",
            markersize=3,
            alpha=0.6,
            label="estimated place centers (not metric pose)",
        )
        ax.set_title(method)
        ax.legend(fontsize=8)
    fig.savefig(args.output / "estimated-trajectories.png", dpi=150)
    plt.close(fig)
    methods = [
        "image",
        "temporal",
        "physical",
        "visual",
        "physical_odometry",
        "temporal_odometry",
    ]
    fig, axes = plt.subplots(
        len(methods) + 1, 1, figsize=(14, 12), constrained_layout=True
    )
    times = np.array([r["stamp"] for r in truth["query"]])
    times -= times[0]
    gt = np.array(
        [
            nodes.index(r["place"]) if r["place"] in nodes else len(nodes)
            for r in truth["query"]
        ]
    )
    for ax, method in zip(axes, methods):
        ax.imshow(
            np.array(predictions[method]["posterior"]).T,
            origin="lower",
            aspect="auto",
            vmin=0,
            vmax=1,
            extent=[times[0], times[-1], -0.5, len(nodes) - 0.5],
            cmap="magma",
        )
        ax.plot(
            times,
            np.where(gt < len(nodes), gt, np.nan),
            color="cyan",
            lw=0.8,
            label="GT known place",
        )
        ax.set_yticks(range(len(nodes)), nodes)
        ax.set_title(method, loc="left", fontsize=9)
    axes[-1].step(times, gt, where="mid", label="GT", color="black")
    for method in ["image", "physical", "physical_odometry"]:
        values = [
            nodes.index(n) if n in nodes else len(nodes)
            for n in predictions[method]["prediction"]
        ]
        axes[-1].plot(times, values, alpha=0.7, label=method)
    axes[-1].set_yticks(range(len(nodes) + 1), nodes + ["unknown"])
    axes[-1].set_xlabel("query elapsed [s]")
    axes[-1].legend(ncol=4, fontsize=8)
    fig.savefig(args.output / "posteriors-errors.png", dpi=150)
    plt.close(fig)
    selection = read(args.results / "uniform12-per-place-selection.json")
    selected = set(selection["selected_ids"])
    fig, axes = plt.subplots(len(nodes), 6, figsize=(15, 9), constrained_layout=True)
    for row, node in enumerate(nodes):
        candidates = [
            (i, r) for i, r in enumerate(topology["observations"]) if r["place"] == node
        ]
        chosen = [item for item in candidates if item[1]["id"] in selected][:3] + [
            item for item in candidates if item[1]["id"] not in selected
        ][:3]
        for ax, (_, frame) in zip(axes[row], chosen):
            with Image.open(frame["rgb"]) as image:
                ax.imshow(image)
            kept = frame["id"] in selected
            ax.set_title(
                f'{node}: {"selected" if kept else "excluded"}\nt={frame["stamp"]:.1f}s',
                fontsize=8,
                color="#148266" if kept else "#c44848",
            )
            ax.axis("off")
    fig.suptitle("Reference place contents and uniform Keyview selection; examples")
    fig.savefig(args.output / "place-keyviews.png", dpi=140)
    plt.close(fig)
    scores = np.load(args.results / "all-visual0.90-query-scores.npz")
    best = scores["similarities"].argmax(axis=1)
    reference_indexes = scores["selected_indexes"]
    mistakes = [
        i
        for i, row in enumerate(truth["query"])
        if predictions["image"]["prediction"][i] != row["place"]
    ]
    unknown = [i for i, row in enumerate(truth["query"]) if row["place"] == "unknown"]
    chosen = list(
        dict.fromkeys(mistakes[:3] + unknown[:: max(1, len(unknown) // 2)][:2] + [0])
    )[:6]
    fig, axes = plt.subplots(
        len(chosen),
        2,
        figsize=(10, 3 * len(chosen)),
        squeeze=False,
        constrained_layout=True,
    )
    matches = []
    for row, i in enumerate(chosen):
        ref = topology["observations"][int(reference_indexes[best[i]])]
        query = observations["query"][i]
        for ax, frame, title in zip(
            axes[row],
            [query, ref],
            [
                f'query GT={truth["query"][i]["place"]}; decision={predictions["image"]["prediction"][i]}',
                f'retrieved reference: {ref["place"]}; cosine={scores["similarities"][i,best[i]]:.3f}',
            ],
        ):
            with Image.open(frame["rgb"]) as image:
                ax.imshow(image)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        matches.append(
            {
                "query_id": query["id"],
                "reference_id": ref["id"],
                "score": float(scores["similarities"][i, best[i]]),
            }
        )
    fig.suptitle("Global VPR retrieval pairs, not local feature correspondences")
    fig.savefig(args.output / "retrieval-pairs.png", dpi=130)
    plt.close(fig)
    write_json(args.output / "retrieval-pairs.json", matches)
    write_json(
        args.output / "artifacts.json",
        {
            "dataset": str(args.dataset.resolve()),
            "results": str(args.results.resolve()),
            "map": str((args.dataset / "map.json").resolve()),
            "map_sha256": hash_file(args.dataset / "map.json"),
            "figures": [p.name for p in sorted(args.output.glob("*.png"))],
            "camera_projection_assumption": "planar base (roll/pitch omitted); fixed optical extrinsics from saved URDF",
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
