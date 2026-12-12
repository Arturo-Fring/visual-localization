"""Достройка ориентиров досъёмки с фиксированными центрами и командой поворота."""

import json

import cv2
import numpy as np
from common import D, K, key, name
from features import local
from frame import H, Map


def build(strategy):
    m = Map()
    shots = np.load(H / "shots.npz")
    n = int(shots["budget"])
    ids = np.arange(n) + (0 if strategy == "directed" else n)
    c = m.xyz[m.anchor]
    r = m.rot[m.anchor]
    stations = shots["station"][ids]
    turns = np.array(
        [cv2.Rodrigues(np.array([0.0, 0.0, t]))[0] for t in shots["turn"][ids]]
    )
    cam = np.concatenate([c[stations], c])
    rot = np.concatenate([turns @ r[stations], r])
    views = [
        local(cv2.cvtColor(cv2.imread(str(H / "shots" / name(i))), cv2.COLOR_BGR2RGB))
        for i in ids
    ]
    views.extend(key(i) for i in m.ids[m.anchor])
    data = triangulate(m, cam, rot, views, shots["ids"][ids])
    print(D.name, strategy, len(data["xyz"]), flush=True)
    np.savez(H / f"new_{strategy}.npz", **data)


def triangulate(m, cam, rot, views, source_ids):
    """Первые n видов новые, остальные дают контекст для триангуляции."""
    n = len(source_ids)
    proj = (
        K
        @ rot.transpose(0, 2, 1)
        @ np.concatenate(
            [np.broadcast_to(np.eye(3), (len(cam), 3, 3)), -cam[:, :, None]], axis=2
        )
    )
    result = []
    for i, (p, d) in enumerate(views[:n]):
        dx = np.linalg.norm(cam - cam[i], axis=1)
        w = dx + 2 * (1 - rot[:, :, 2] @ rot[i, :, 2])
        w[(dx < 0.25) | (dx > 5)] = np.inf
        # Один дескриптор нового ракурса — одна пространственная гипотеза.
        best = np.full(len(p), np.inf)
        pts = np.zeros((len(p), 3))
        for j in w.argsort()[:12]:
            if not np.isfinite(w[j]):
                continue
            q, e = views[j]
            if min(len(d), len(e)) < 2:
                continue
            knn = cv2.BFMatcher().knnMatch(d, e, k=2)
            matches = [
                (a.queryIdx, a.trainIdx, a.distance / b.distance)
                for a, b in knn
                if a.distance < 0.8 * b.distance
            ]
            if not matches:
                continue
            a, b, ratio = np.array(matches).T
            a, b = a.astype(int), b.astype(int)
            x = cv2.triangulatePoints(
                proj[i], proj[j], p[a].astype(float).T, q[b].astype(float).T
            ).T
            good = abs(x[:, 3]) > 1e-8
            x[good] /= x[good, 3:]
            err = np.zeros(len(a))
            for idx, uv in ((i, p[a]), (j, q[b])):
                pix = x @ proj[idx].T
                good &= (pix[:, 2] > 0.25) & (pix[:, 2] < 15)
                err = np.maximum(
                    err,
                    np.linalg.norm(
                        uv - pix[:, :2] / np.maximum(pix[:, 2:], 1e-8), axis=1
                    ),
                )
            s = x[:, :3] - cam[i]
            t = x[:, :3] - cam[j]
            sin = np.linalg.norm(np.cross(s, t), axis=1) / np.maximum(
                np.linalg.norm(s, axis=1) * np.linalg.norm(t, axis=1), 1e-8
            )
            score = ratio + (err + 1) / np.maximum(1, sin * K[0, 0])
            ok = good & (err < 1.5) & (sin > np.sin(np.deg2rad(3))) & (score < best[a])
            best[a[ok]] = score[ok]
            pts[a[ok]] = x[ok, :3]
        valid = np.isfinite(best)
        result.append(
            (
                (pts[valid] + m.center) @ m.basis.T / m.scale,
                d[valid],
                p[valid],
                np.full(valid.sum(), source_ids[i]),
            )
        )
    data = dict(
        zip(["xyz", "d", "uv", "ids"], map(np.concatenate, zip(*result)), strict=True)
    )
    return data


def extended_bank(strategy):
    import torch
    from locate import CameraMap

    torch.set_num_threads(1)
    f = np.load(H / f"new_{strategy}.npz")
    model = CameraMap("clean", "safe")
    n = len(f["ids"])
    model.view = np.r_[model.view, len(model.ids) + np.arange(n)]
    model.ids = np.r_[model.ids, f["ids"]]
    model.xyz = np.vstack([model.xyz, f["xyz"].astype("f")])
    model.uv = np.vstack([model.uv, f["uv"]])
    model.track = np.r_[model.track, model.track.max() + 1 + np.arange(n)]
    model.bank = torch.cat(
        [model.bank, torch.as_tensor(f["d"], device="cuda", dtype=torch.float16).T], 1
    )
    return model


def test(strategy, reserve=False):
    model = extended_bank(strategy)
    for prefix, count in (
        [("reserve_", 900)] if reserve else [("", 1200), ("offset_", 600)]
    ):
        results = []
        for i in range(count):
            with np.load(H / (prefix + "cache") / f"{i:05}.npz") as data:
                row = model.predict(data["p"], data["d"])
            row.pop("support", None)
            results.append(row)
        (H / f"{prefix}new_{strategy}.json").write_text(json.dumps(results))
        print(D.name, strategy, prefix, sum(v["n"] > 0 for v in results), flush=True)


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    for label in ("directed", "random"):
        if "--test" in sys.argv:
            test(label, "--reserve" in sys.argv)
        else:
            build(label)
