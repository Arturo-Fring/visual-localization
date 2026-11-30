#!/usr/bin/env python3
"""Bound URDF collision footprint for recorded joint configurations (offline)."""

from __future__ import annotations
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import collada
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.scene_geometry import pose_matrix
from uirs.research.lab import hash_file, write_json


def origin(element: ET.Element | None) -> np.ndarray:
    if element is None:
        return np.eye(4)
    return pose_matrix(element.get("xyz", "0 0 0") + " " + element.get("rpy", "0 0 0"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--joints", type=Path, required=True)
    parser.add_argument(
        "--packages", type=Path, default=Path.home() / "youbot_sim_ws/src"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = ET.parse(args.urdf).getroot()
    sources = {args.urdf.resolve()}
    local = {}
    for link in root.findall("link"):
        chunks = []
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            mesh = geometry.find("mesh")
            if mesh is not None:
                uri = mesh.get("filename")
                if not uri.startswith("package://"):
                    raise ValueError("Unsupported URDF mesh URI")
                path = (args.packages / uri[len("package://") :]).resolve()
                if not path.is_relative_to(args.packages.resolve()):
                    raise ValueError("Mesh path escapes package root")
                sources.add(path)
                dae = collada.Collada(str(path))
                # Gazebo Classic ColladaLoader applies scene transforms and units,
                # but ignores asset/up_axis. Match that loader, not a Y-up conversion.
                # https://github.com/gazebosim/gazebo-classic/blob/gazebo11/gazebo/common/ColladaLoader.cc
                vertices = np.concatenate(
                    [
                        np.asarray(p.vertex)
                        for bound in dae.scene.objects("geometry")
                        for p in bound.primitives()
                    ]
                )
                vertices *= (dae.assetInfo.unitmeter or 1) * np.array(
                    [float(v) for v in mesh.get("scale", "1 1 1").split()]
                )
            else:
                box, sphere, cylinder = (
                    geometry.find("box"),
                    geometry.find("sphere"),
                    geometry.find("cylinder"),
                )
                if box is not None:
                    half = np.array([float(v) for v in box.get("size").split()]) / 2
                elif sphere is not None:
                    half = np.full(3, float(sphere.get("radius")))
                elif cylinder is not None:
                    half = np.array(
                        [float(cylinder.get("radius"))] * 2
                        + [float(cylinder.get("length")) / 2]
                    )
                else:
                    raise ValueError("Unsupported URDF primitive")
                vertices = (
                    np.array(
                        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                    )
                    * half
                )
            transform = origin(collision.find("origin"))
            chunks.append(vertices @ transform[:3, :3].T + transform[:3, 3])
        if chunks:
            local[link.get("name")] = np.concatenate(chunks)
    joints = root.findall("joint")
    records = json.loads(args.joints.read_text())
    if not records or any(not row["positions"] for row in records):
        raise ValueError("Missing recorded articulation")
    max_radius, min_z, max_z = 0.0, float("inf"), -float("inf")
    # Meshes are cached once; every recorded arm configuration is evaluated.
    for row in records:
        transforms = {"base_footprint": np.eye(4)}
        pending = joints[:]
        while pending:
            progressed = []
            for joint in pending:
                parent, child = joint.find("parent").get("link"), joint.find(
                    "child"
                ).get("link")
                if parent not in transforms:
                    continue
                motion = np.eye(4)
                joint_type = joint.get("type")
                value = row["positions"].get(joint.get("name"), 0.0)
                axis_element = joint.find("axis")
                axis = np.array(
                    [
                        float(v)
                        for v in (
                            axis_element.get("xyz")
                            if axis_element is not None
                            else "1 0 0"
                        ).split()
                    ]
                )
                if joint_type in ("revolute", "continuous"):
                    motion[:3, :3] = Rotation.from_rotvec(
                        axis / np.linalg.norm(axis) * value
                    ).as_matrix()
                elif joint_type == "prismatic":
                    motion[:3, 3] = axis * value
                elif joint_type != "fixed":
                    raise ValueError("Unsupported joint type")
                transforms[child] = (
                    transforms[parent] @ origin(joint.find("origin")) @ motion
                )
                progressed.append(joint)
            if not progressed:
                raise ValueError("Disconnected URDF links")
            pending = [joint for joint in pending if joint not in progressed]
        for name, vertices in local.items():
            transform = transforms[name]
            world = vertices @ transform[:3, :3].T + transform[:3, 3]
            max_radius = max(
                max_radius, float(np.linalg.norm(world[:, :2], axis=1).max())
            )
            min_z = min(min_z, float(world[:, 2].min()))
            max_z = max(max_z, float(world[:, 2].max()))
    write_json(
        args.output,
        {
            "recorded_configurations": len(records),
            "max_collision_radius_m": max_radius,
            "collision_z_range_m": [min_z, max_z],
            "certified_radius_m": 0.6,
            "fits_radius": max_radius < 0.6,
            "camera_optical_from_base_footprint": transforms[
                "uirs_camera_optical_frame"
            ].tolist(),
            "source_hashes": {str(path): hash_file(path) for path in sorted(sources)},
            "joint_trace_sha256": hash_file(args.joints),
            "limitations": [
                "Recorded articulation only, not all reachable arm configurations",
                "Wheel/roller joint rotation set to zero; cylinder/box circumradius bound used",
                "Body roll/pitch controlled separately by runner; vertical slab assumes flat floor",
            ],
        },
    )
    print("max radius", max_radius, "z", min_z, max_z)


if __name__ == "__main__":
    main()
