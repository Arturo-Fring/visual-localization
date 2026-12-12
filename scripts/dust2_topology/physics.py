"""Независимая разметка конфигураций по BVH исходной сцены, фоновый Blender."""

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import itertools

from lab_dust2_assets import GLTF_TO_WORLD, SOURCE_TO_GLTF, audit_assets
from lab_dust2_geometry import DOWN, box_tree, classify, mesh_layer, tree

BASE = ROOT / ".lab/dust2"


def evaluate(site, physical, visual, props):
    dest = BASE / "topology" / site
    atlas = np.load(BASE / "atlas" / site / "eval/plan.npz")
    frame = np.load(dest / "frame.npz")
    gt = atlas["poses"][frame["ids"], :3]
    x = frame["xyz"][:, :2]
    selected = frame["anchor"]
    a, b = x[selected], gt[selected, :2]
    u, _, v = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    r = u @ v
    assert np.linalg.det(r) > 0
    s = ((a - a.mean(0)) @ r * (b - b.mean(0))).sum() / ((a - a.mean(0)) ** 2).sum()
    t = b.mean(0) - a.mean(0) @ r * s
    shape = frame["shape"]
    xy = (np.indices(shape).reshape(2, -1).T * 0.1 + frame["origin"]) @ r * s + t
    level = np.median(gt[:, 2]) - 0.55
    lo = np.r_[xy.min(0) - 1, level - 1]
    hi = np.r_[xy.max(0) + 1, level + 1.5]
    print(site, len(xy), "scale", s, "level", level, flush=True)
    layers = [mesh_layer(objects, (lo, hi)) for objects in [physical, visual]]
    layers += [
        p for p in props if (p[0].max(0) > lo).all() and (p[0].min(0) < hi).all()
    ]
    world, view, *others = map(tree, layers)
    bins = {}
    for layer in layers:
        for pt in np.unique(layer[0], axis=0):
            if (pt > lo).all() and (pt < hi).all():
                bins.setdefault(tuple(np.floor(pt[:2]).astype(int)), []).append(pt)
    bins = {k: np.array(v) for k, v in bins.items()}

    def contains_vertex(low, high):
        # BVH пересекает грани коробки. Целиком вложенная деталь не касается ни одной грани.
        for j in range(math.floor(low[0]), math.floor(high[0]) + 1):
            for k in range(math.floor(low[1]), math.floor(high[1]) + 1):
                pts = bins.get((j, k))
                if pts is not None and np.any(((pts >= low) & (pts <= high)).all(1)):
                    return True
        return False

    top = np.full(len(xy), np.nan)
    codes = np.zeros(len(xy), "u1")
    height = np.full(len(xy), np.nan)
    rad = 0.426
    offsets = [(x, y) for x in [-rad, 0, rad] for y in [-rad, 0, rad]]
    design = np.c_[offsets, np.ones(9)]
    fit = np.linalg.pinv(design)
    for i, (x, y) in enumerate(xy):
        h = []
        for dx, dy in offsets:
            p, n, _, _ = world.ray_cast((x + dx, y + dy, level + 0.36), DOWN, 0.72)
            if p is None or abs(n.z) < math.cos(math.radians(8)):
                break
            h.append(p.z)
        if len(h) < 9:
            continue
        height[i] = h[4]
        top[i] = max(h)
        codes[i] = 1
        co = fit @ h
        if (
            np.linalg.norm(co[:2]) > math.tan(math.radians(8))
            or np.max(abs(design @ co - h)) > 0.025
        ):
            continue
        low = np.array([x - rad, y - rad, max(h) + 0.045])
        high = np.array([x + rad, y + rad, max(h) + 0.65])
        cube = box_tree(low, high)
        codes[i] = 2
        if world.overlap(cube) or any(bvh.overlap(cube) for bvh in others):
            continue
        codes[i] = 3
        if view.overlap(cube):
            continue
        if not contains_vertex(low, high):
            codes[i] = 4
    fingerprints = {}
    for tag in [
        "graph",
        "short",
        "medium",
        "strict",
        *[f"{t}_{r}" for t in ("band", "area_margin") for r in (0.1, 0.426, 0.852)],
    ]:
        if not (dest / (tag + ".json")).exists():
            continue
        filename = "sweep.json" if tag == "graph" else "sweep_" + tag + ".json"
        raw = (dest / (tag + ".json")).read_bytes()
        fingerprints[tag] = hashlib.sha256(raw).hexdigest()
        graph = json.loads(raw)
        sweep = []
        for link in graph["links"]:
            ids = np.ravel_multi_index(np.array(link["path"]).T, shape)
            status = "clear"
            for a, b in itertools.pairwise(ids):
                if codes[a] != 4 or codes[b] != 4:
                    status = "cell"
                    break
                if (
                    abs(height[a] - height[b])
                    > math.tan(math.radians(8)) * s * 0.1 + 0.012
                ):
                    status = "step"
                    break
                low = np.r_[np.minimum(xy[a], xy[b]) - rad, min(top[a], top[b]) + 0.045]
                high = np.r_[np.maximum(xy[a], xy[b]) + rad, max(top[a], top[b]) + 0.65]
                cube = box_tree(low, high)
                if any(
                    obj.overlap(cube) for obj in [world, view, *others]
                ) or contains_vertex(low, high):
                    status = "swept"
                    break
            sweep.append([link["a"], link["b"], status])
        (dest / "eval" / filename).write_text(json.dumps(sweep) + "\n")
    (dest / "eval/graph_hashes.json").write_text(
        json.dumps(fingerprints, sort_keys=True, indent=2) + "\n"
    )
    print(site, np.bincount(codes), flush=True)
    np.savez(
        dest / "eval/physical.npz",
        rot=r,
        scale=s,
        translation=t,
        code=codes.reshape(shape),
        floor=height.reshape(shape),
    )


def main():
    report, groups, _, _, props = audit_assets(ROOT.parent / "assets/dust2")
    assert (
        report["sha256"]["dust2_layers.blend"]
        == json.loads((BASE / "global-audit-connected.json").read_text())[
            "scene_sha256"
        ]
    )
    physical, _ = classify(bpy.data.collections["COLLISION"].objects, groups)
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type == "MESH"]
    transform = np.eye(4)
    transform[:3, :3] = GLTF_TO_WORLD @ SOURCE_TO_GLTF @ GLTF_TO_WORLD.T
    for o in physical:
        if np.allclose(o.matrix_world, np.eye(4)):
            o.matrix_world = Matrix(transform)
        else:
            np.testing.assert_allclose(o.matrix_world, transform, atol=1e-6)
    for site in sys.argv[sys.argv.index("--") + 1 :]:
        evaluate(site, physical, visual, props)


if __name__ == "__main__":
    main()
