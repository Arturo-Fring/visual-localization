#!/usr/bin/env python3
"""Векторный план размеченного сектора A по существующей геометрии COLLADA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import collada
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
import numpy as np
from shapely import box, polygons, union_all
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "configs/visualization/dust2-a-callouts.json"
LEVELS = {"lower": "#d7e5ed", "main": "#edeae2", "upper": "#f0e2c6", "ramp": "#cedaeb",
          "structures": "#b8c0c6"}
INK = "#26333c"
BLUE = "#325f83"
ACCENT = "#9c5535"


def mesh_vertices(dae_path):
    """Получить те же вершины и индексы, что переданы Gazebo."""
    primitive, = collada.Collada(str(dae_path)).geometries[0].primitives
    return np.asarray(primitive.vertex), np.asarray(primitive.vertex_index)


def projected_surfaces(export):
    """Выделить верхние грани пола и вертикальную проекцию препятствий."""
    groups = {name: [] for name in LEVELS}
    for path in sorted((export / "meshes").glob("MAP_*.dae")):
        name = path.stem
        floor = name.startswith("MAP_ground_")
        is_structure = name.startswith(("MAP_wall_", "MAP_car_", "MAP_crate_", "MAP_wood_beam"))
        if not (floor or is_structure):
            continue
        vertices, idx = mesh_vertices(path)
        triangles = vertices[idx]
        ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        area = np.cross(ab, ac)[:, 2]
        keep = (area > .015) if floor else (np.abs(area) > .065)
        if not np.any(keep):
            continue
        valid = triangles[keep]
        shape = polygons(valid[:, :, :2])
        if is_structure:
            groups["structures"].extend(shape)
        elif name == "MAP_ground_pave":
            groups["ramp"].extend(shape)
        else:
            z = valid[:, :, 2].mean(axis=1)
            for match, level in [(z < -1, "lower"), ((z >= -1) & (z <= 1), "main"), (z > 1, "upper")]:
                groups[level].extend(shape[match])
    domain = box(-67, -42, 17, 15)
    return {key: union_all(parts, grid_size=.02).intersection(domain).simplify(.07, preserve_topology=True)
            for key, parts in groups.items()}


def each_polygon(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield orient(geometry)
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from each_polygon(child)


def draw_geometry(ax, surfaces):
    for name in ("lower", "main", "upper", "ramp", "structures"):
        for poly in each_polygon(surfaces[name]):
            if poly.area < .12:
                continue
            rings = [PlotPath(list(ring.coords), closed=True)
                     for ring in [poly.exterior, *poly.interiors]]
            ax.add_patch(PathPatch(PlotPath.make_compound_path(*rings), facecolor=LEVELS[name],
                                   edgecolor="#626e77" if name == "structures" else "#8f969c",
                                   linewidth=.40, zorder=1 if name != "structures" else 2))


def make_figure(export, annotation, output, outline_path):
    data = json.loads(annotation.read_text())
    source = json.loads((export / "conversion.json").read_text())
    if source["sha256"] != data["source_glb_sha256"] or source["meters_per_source_meter"] != 1.0:
        raise ValueError("Разметка создана для другого масштаба или источника")
    positions = data["markers_xyz_m"]
    for row in data["callouts"]:
        key = row["marker"]
        if key != "long_doors" and positions[key] != source["markers_m"]["NAV_" + key]:
            raise ValueError(f"Маркер {key} расходится с моделью")
    vertices = projected_surfaces(export)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "text.color": INK})
    fig = plt.figure(figsize=(7.16, 5.2), facecolor="white")
    ax = fig.add_axes([.08, .36, .86, .59])
    draw_geometry(ax, vertices)
    for links in data["candidate_traces"].values():
        points = np.asarray([positions[node] for node in links])
        ax.plot(points[:, 0], points[:, 1], color=BLUE, lw=1.05, ls=(0, (3, 2)), zorder=3)
    blocked = np.asarray([positions[node] for node in data["stairs_gap"]])
    ax.plot(blocked[:, 0], blocked[:, 1], color=ACCENT, lw=1.1, ls=":", zorder=4)
    for row in data["callouts"]:
        x, y, _ = positions[row["marker"]]
        lx, ly = row["label_xy_m"]
        ax.scatter(x, y, s=9, fc=INK, ec="white", lw=.4, zorder=6)
        ax.annotate(row["label"], xy=(x, y), xytext=(lx, ly), ha="center",
                    va="center", annotation_clip=False,
                    fontweight="bold" if row["label"] == "A Site" else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#67737a", "lw": .5, "shrinkA": 1.7},
                    bbox={"fc": "white", "ec": "none", "alpha": .91, "pad": .55}, zorder=7)
    for view in data["rgbd_capture"]:
        x, y, _, _, _, yaw = view["xyz_rpy_m_rad"]
        ax.scatter(x, y, marker=(3, 0, np.rad2deg(yaw)-90), s=65,
                   color="white", edgecolor=ACCENT, linewidth=.85, zorder=5)
    ax.set(xlim=(-68, 23), ylim=(-43, 21), xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.set_xticks(np.arange(-60, 21, 20))
    ax.set_yticks(np.arange(-40, 21, 10))
    ax.tick_params(length=2.2, width=.6, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(linewidth=.6, color=INK)
    ax.text(-67.4, 20.7, "(a)", weight="bold", va="top")

    profile = fig.add_axes([.14, .11, .33, .115])
    ramp = np.asarray([positions[key] for key in ("ramp_top", "ramp_mid", "ramp_bot")])
    run = np.linalg.norm(ramp[:, :2] - ramp[0, :2], axis=1)
    profile.plot(run, ramp[:, 2], "-o", ms=3, color=BLUE, lw=1.15)
    profile.set(xlim=(-.5, 14.5), ylim=(-4, .55), xticks=[0, 7, 14], yticks=[-3.5, 0],
                xlabel="Horizontal run (m)", ylabel="z (m)")
    profile.tick_params(length=2.1, width=.6)
    profile.spines[["top", "right"]].set_visible(False)
    profile.spines[["left", "bottom"]].set(linewidth=.6)
    profile.text(.01, 1.2, "(b) A Ramp profile", transform=profile.transAxes, weight="bold")
    handles = [
        Patch(fc=LEVELS["upper"], ec="#8f969c", label="Upper surface"),
        Patch(fc=LEVELS["lower"], ec="#8f969c", label="Lower surface"),
        Patch(fc=LEVELS["structures"], ec="#626e77", label="Structure footprint"),
        Line2D([], [], lw=1, ls=(0, (3, 2)), color=BLUE, label="Candidate passage"),
        Line2D([], [], lw=1.1, ls=":", color=ACCENT, label="Stair section"),
        Line2D([], [], marker="^", ms=5, mfc="white", mec=ACCENT, lw=0, label="Pilot camera pose"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.55, .096), ncols=1,
               frameon=False, handlelength=2.0, borderaxespad=0, labelspacing=.24)
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg"):
        fig.savefig(output.with_suffix(ext), facecolor="white")
    plt.close(fig)
    if outline_path:
        outline_path.parent.mkdir(parents=True, exist_ok=True)
        outline_path.write_text(json.dumps({key: [list(poly.exterior.coords) for poly in each_polygon(geo)
                                                    if poly.area >= .12] for key, geo in vertices.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Каталог COLLADA от lab_import_dust2_a.py")
    parser.add_argument("--annotation", type=Path, default=ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/lab_evidence/rerun/dust2-a-plan")
    parser.add_argument("--outlines", type=Path, default=ROOT / ".lab/rerun/dust2-outlines.json")
    args = parser.parse_args()
    make_figure(args.export, args.annotation, args.output, args.outlines)


if __name__ == "__main__":
    main()
