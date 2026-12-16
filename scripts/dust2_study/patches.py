"""Replay five manual simulator crops. Ramps are explicitly synthetic."""

from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.extend(os.environ.get("PYTHONPATH", "").split(":"))
from wheel import rf, OUT, LAB, bpy, Matrix, np
from wheel_links import test
from collections import Counter
from combine import Network, labels


def main():
    data = rf.read(OUT / "wheel-linked.json")
    source, groups, _, _, props = rf.audit_assets(LAB.parent / "assets/dust2")
    assert data["scene_sha256"] == source["sha256"]["dust2_layers.blend"]
    physical, _ = rf.classify(bpy.data.collections["COLLISION"].objects, groups)
    transform = np.eye(4)
    transform[:3, :3] = rf.GLTF_TO_WORLD @ rf.SOURCE_TO_GLTF @ rf.GLTF_TO_WORLD.T
    for obj in physical:
        if np.allclose(obj.matrix_world, np.eye(4), atol=1e-6):
            obj.matrix_world = Matrix(transform)
        elif not np.allclose(obj.matrix_world, transform, atol=1e-6):
            raise ValueError(obj.name)
    visual = [o for o in bpy.data.collections["VISUAL"].objects if o.type == "MESH"]
    network = Network(data)
    groups = labels(network)
    order = [g for g, _ in Counter(groups.values()).most_common()]
    raw = rf.read(LAB.parent / "assets/dust2/raw/de_dust2.gltf")
    dust = {
        i
        for i, m in enumerate(raw["materials"])
        if m.get("extras", {}).get("vmat", {}).get("Name")
        == "materials/effects/smoke/dust_001b.vmat"
    }
    effects = {
        m["name"]
        for m in raw["meshes"]
        if all(p.get("material") in dust for p in m["primitives"])
    }
    patches = []
    for name, i, j, center, radius in [
        ("G07-G02", 1, 2, [8.4, -16, 0], 4),
        ("C1-C9", 1, 9, [-12, 2.4, 0], 5),
        ("C2-C10", 2, 10, [73, -33.5, 3], 6),
        ("C2-C6", 2, 6, [19.8, -27, 0.1], 5),
        ("C5-C1", 5, 1, [-24.5, 22, 3.15], 10),
    ]:
        crop = np.array([np.array(center) - radius - 1, np.array(center) + radius + 1])
        phys = rf.mesh_layer(physical, crop)
        full = rf.tree(rf.mesh_layer(visual, crop))
        vis = rf.mesh_layer(
            [
                o
                for o in visual
                if name not in ("G07-G02", "C1-C9") or o.name not in effects
            ],
            crop,
        )
        entities = [("entity", rf.tree(layer)) for layer in props]
        left, right = (
            [
                k
                for k, p in network.positions.items()
                if groups[k] == order[g - 1] and np.linalg.norm(p - center) < radius
            ]
            for g in (i, j)
        )
        pairs = []
        for u in left:
            for v in right:
                a, b = network.positions[u], network.positions[v]
                d = np.linalg.norm(a - b)
                if d < 3.6 and abs(a[2] - b[2]) < 0.32:
                    pairs.append((d + 0.1 * np.linalg.norm((a + b) / 2 - center), u, v))
        world, visible = rf.tree(phys), rf.tree(vis)
        trees = [("physical", world), ("visual", visible), *entities]
        reasons = Counter()
        for _, u, v in sorted(pairs):
            a, b = network.positions[u], network.positions[v]
            path, reason = test(a, b, world, visible, trees)
            if path:
                patches.append(dict(ends=[u, v], xyz=path, zone=name))
                break
            reasons[reason] += 1
        else:
            if name in ("G07-G02", "C1-C9"):
                raise RuntimeError(f"No original road in {name}")
            for _, u, v in sorted(pairs):
                a, b = network.positions[u], network.positions[v]
                if a[2] > b[2]:
                    a, b, u, v = b, a, v, u
                delta = b - a
                length = np.linalg.norm(delta[:2])
                if (
                    length < 1.8
                    or min(abs(delta[:2])) > 0.001
                    or not 0.08 < delta[2] < 0.24
                ):
                    continue
                side = np.array([-delta[1], delta[0], 0]) * 0.38 / length
                for frac in (0.38, 0.48, 0.58, 0.68):
                    point = a + frac * delta
                    point[2] = b[2] + 0.03
                    if (point[2] - a[2]) / (length * frac) > 0.39:
                        continue
                    strip = np.array(
                        [p + s for p in (a, point, b) for s in (-side, side)]
                    )

                    def added(layer):
                        xyz, faces = layer
                        extra = np.array([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]])
                        return rf.tree(
                            (
                                np.vstack([xyz, strip]),
                                np.vstack([faces, extra + len(xyz)]),
                            )
                        )

                    w, t = added(phys), added(vis)
                    path, reason = test(
                        a, b, w, t, [("physical", w), ("visual", t), *entities]
                    )
                    if path:
                        patches.append(
                            dict(ends=[u, v], xyz=path, zone=name, ramp=strip.tolist())
                        )
                        break
                if path:
                    break
        patch = next(e for e in patches if e["zone"] == name)
        a, b = [network.positions[k] for k in patch["ends"]]
        _, original = test(
            a, b, world, full, [("physical", world), ("visual", full), *entities]
        )
        if "ramp" not in patch:
            assert original == "visual", (name, original)
        assert original
        patch["original_refusal"] = original
        print("original", name, original, flush=True)
        print(
            name,
            reasons,
            [(e["ends"], "ramp" in e) for e in patches if e["zone"] == name],
            flush=True,
        )
        rf.write_json(OUT / "patches.json", patches)
    data["edges"].extend(patches)
    rf.write_json(OUT / "wheel-local.json", data)


if __name__ == "__main__":
    main()
