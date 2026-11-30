#!/usr/bin/env python3
"""Freeze explicit collision-checked routes and place areas before query collection."""

from __future__ import annotations
import json, math, sys
from pathlib import Path
from shapely.geometry import shape, LineString, Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import write_json, hash_file


def main() -> None:
    source = ROOT / ".lab/maps/house-physical-v2/collision-map.json"
    scene = json.loads(source.read_text())
    obstacles = [shape(r["inflated"]) for r in scene["obstacles"]]
    base = [[-4, -0.25], [-1.4, -0.25], [-1.4, 0.65], [1.2, 0.7], [4.2, 0.2]]
    forward = [p + [0.0] for p in base]
    backward = [p + [math.pi] for p in reversed(base)]
    routes = {
        "reference": forward + [base[-1] + [math.pi]] + backward[1:],
        "validation": backward + [base[0] + [0.0]] + forward[1:],
        "query": [[1.2, 0.7, math.pi]]
        + [p + [math.pi] for p in reversed(base[:3])]
        + [base[0] + [0.0]]
        + forward[1:]
        + [[4.2, -2.8, 0.0], [4.2, 0.2, 0.0]],
    }
    certificates = {}
    for name, points in routes.items():
        clearances = []
        for a, b in zip(points, points[1:]):
            path = LineString([a[:2], b[:2]]) if a[:2] != b[:2] else Point(a[:2])
            clearance = min(path.distance(o) for o in obstacles)
            if clearance < 0.1:
                raise ValueError(
                    (name, a, b, "insufficient tracking margin", clearance)
                )
            clearances.append(clearance)
        certificates[name] = {
            "waypoints": points,
            "extra_clearance_m": min(clearances),
            "length_m": sum(
                math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:])
            ),
        }
    certificate = ROOT / "configs/scenarios/house-route-certificate.json"
    write_json(
        certificate,
        {
            "scene": "AWS Small House",
            "footprint_radius_m": 0.6,
            "tracking_margin_m": 0.1,
            "vertical_slab_m": [0.04, 1.2],
            "source_hashes": scene["source_hashes"],
            "collision_map_sha256": hash_file(source),
            "routes": certificates,
            "status": "collision_checked_path; dynamic traversal pending",
        },
    )
    areas = [
        {
            "id": "west",
            "bounds_xy": [-4.6, -0.8, -2.4, 1.1],
            "center_xy": [-3.2, -0.25],
        },
        {
            "id": "doorway",
            "bounds_xy": [-2.4, -0.8, -0.2, 1.1],
            "center_xy": [-1.4, 0.2],
        },
        {"id": "living", "bounds_xy": [-0.2, -0.3, 2.6, 1.2], "center_xy": [1.2, 0.7]},
        {"id": "kitchen", "bounds_xy": [2.6, -0.3, 4.8, 1.2], "center_xy": [4.2, 0.2]},
    ]
    edges = [
        {
            "source": a,
            "target": b,
            "length_m": length,
            "bidirectional": True,
            "evidence_kind": "collision_checked_path",
            "evidence_path": str(certificate),
            "evidence_sha256": hash_file(certificate),
            "traversal_status": "pending",
        }
        for a, b, length in [
            ("west", "doorway", 2.25),
            ("doorway", "living", 0.45 + math.hypot(2.6, 0.05)),
            ("living", "kitchen", math.dist(base[-2], base[-1])),
        ]
    ]
    write_json(
        ROOT / "configs/scenarios/house-topology-v1.json",
        {
            "schema_version": 1,
            "areas": areas,
            "physical_edges": edges,
            "unknown": "outside all declared areas",
            "notes": "Exploratory route-conditioned physical place graph; not complete house topology; no visual edges implied",
        },
    )
    jobs = []
    for name, speed, seconds in [
        ("reference", 0.16, 170),
        ("validation", 0.12, 210),
        ("query", 0.18, 210),
    ]:
        path = ROOT / f"configs/scenarios/house-route-{name}.json"
        write_json(
            path,
            {
                "run_id": "house_sequence_" + name,
                "route_id": name,
                "certificate": str(certificate),
                "certificate_sha256": hash_file(certificate),
                "speed": speed,
                "record_seconds": seconds,
            },
        )
        jobs.append(
            {
                "id": "house-route-" + name,
                "argv": [
                    "bash",
                    "{repo}/scripts/lab_simulation_host.sh",
                    "--house-route",
                    "--execute",
                    "--config",
                    str(path),
                    "--output",
                    "{attempt}/capture",
                ],
                "inputs": [
                    str(path),
                    str(certificate),
                    "{repo}/scripts/lab_house_route.py",
                    "{repo}/uirs/research/route_control.py",
                    "{repo}/scripts/lab_simulation_host.sh",
                    "{repo}/scripts/lab_ros_entry.sh",
                ]
                + [
                    "{repo}/robot/ros1/uirs_youbot_sim",
                    "{repo}/scripts/lab_simulation.py",
                    "/home/arthur-u/youbot_sim_ws/src/youbot_description",
                    "/home/arthur-u/youbot_sim_ws/src/youbot_simulation/youbot_gazebo_control",
                    "/home/arthur-u/youbot_sim_ws/src/mecanum_drive_controller",
                    "/home/arthur-u/youbot_sim_ws/devel/lib/libmecanum_drive_controller.so",
                    "/home/arthur-u/youbot_sim_ws/devel/lib/libuirs_mecanum_friction_plugin.so",
                ],
                "timeout_s": 640,
                "reserve_bytes": 6000000000,
            }
        )
    write_json(ROOT / "configs/lab/house-routes.json", {"jobs": jobs})
    print(
        {
            k: {n: v for n, v in r.items() if n != "waypoints"}
            for k, r in certificates.items()
        }
    )


if __name__ == "__main__":
    main()
