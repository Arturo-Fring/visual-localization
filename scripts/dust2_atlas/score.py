"""Оценщик Atlas. Только здесь камеры и глубина сопоставляются с симулятором."""

import json
import sys

import cv2
import numpy as np
from common import D, apply, sim3
from scipy.spatial import cKDTree

E = D / "eval"
PLAN = dict(np.load(E / "plan.npz"))
GT = PLAN["poses"]


def rotation(p):
    yaw, pitch = p[:, 3:].T
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.stack(
        [np.c_[s, -c, s * 0], np.c_[-c * b, -s * b, -a], np.c_[a * c, a * s, -b]],
        axis=-1,
    )


def reg(T, ids, metric=False):
    tr = sim3(T[:, :3, 3], GT[ids, :3], metric)
    err = np.linalg.norm(apply(T[:, :3, 3], tr) - GT[ids, :3], axis=1)
    ang = np.rad2deg(
        np.arccos(
            np.clip(
                ((tr[1].T @ T[:, :3, :3] * rotation(GT[ids])).sum((1, 2)) - 1) / 2,
                -1,
                1,
            )
        )
    )
    return tr, err, ang


def node(pos):
    return PLAN["labels"][cKDTree(PLAN["vertices"][:, :2]).query(pos[:, :2])[1]]


def pct(arr):
    return np.percentile(arr, [5, 50, 95]).tolist()


def local(method):
    records = []
    for f in sorted((D / method).glob("[0-9]*.npz")):
        with np.load(f) as a:
            ids = a["ids"]
            tr, err, ang = reg(a["T"], ids)

            def relative(R):
                return R[:-1].transpose(0, 2, 1) @ R[1:]

            prod = relative(a["T"][:, :3, :3].astype(float)) * relative(
                rotation(GT[ids])
            )
            rpe = np.rad2deg(np.arccos(np.clip((prod.sum((1, 2)) - 1) / 2, -1, 1)))
            seconds = float(a["seconds"])
            j = len(ids) // 2
            z = a["z"][j].astype("f")
            c = a["conf"][j].astype("f")
        gt = np.load(E / "z" / f"{ids[j]:05}.npy").astype("f")
        z = cv2.resize(z, (480, 360))
        c = cv2.resize(c, (480, 360))
        mask = (gt > 0.25) & (gt < 15) & (z > 0) & np.isfinite(z)
        ratio = z[mask] / gt[mask]
        # Диагностический нижний предел при идеальной поправке масштаба глубины.
        residual = np.abs(ratio / np.median(ratio) - 1)
        high = c[mask] >= np.median(c[mask])
        records.append(
            [
                int(f.stem),
                tr[0],
                np.sqrt(np.mean(err**2)),
                np.median(ang),
                np.mean(abs(ratio * tr[0] - 1)),
                np.mean(residual),
                np.mean(residual[high]),
                mask.mean(),
                np.mean(rpe),
                seconds,
            ]
        )
    data = np.array(records)
    np.savetxt(
        E / f"{method}_windows.csv",
        data,
        delimiter=",",
        header="offset,scale,rmse,angle,absrel,oracle,top_half,coverage,rotation_step,seconds",
    )
    return {
        "n": len(data),
        "scale": pct(data[:, 1]),
        "rmse": pct(data[:, 2]),
        "angle": pct(data[:, 3]),
        "rpe": pct(data[:, 8]),
        "seconds": pct(data[:, 9]),
        "depth_mean": data[:, 4:8].mean(0).tolist(),
    }


def map_score(tag):
    data = np.load(D / tag / "sparse.npz")
    ok = data["valid"]
    ids = data["ids"][ok]
    T = data["T"][ok]
    tr, err, ang = reg(T, ids)
    np.savez(
        E / f"{tag}_aligned.npz",
        ids=ids,
        center=apply(T[:, :3, 3], tr),
        angle=ang,
        error=err,
    )
    out = {
        "kept": len(ids),
        "registered": len(ok),
        "scale": tr[0],
        "ate": np.sqrt(np.mean(err**2)),
        "err": pct(err),
        "angle": pct(ang),
        "bad": int((err > 1).sum()),
    }
    gt = PLAN["queries"]
    for split in ["queries", "stress"]:
        f = D / tag / f"{split}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        assert len(rows) == len(gt)
        valid = np.array([r["n"] > 0 for r in rows])
        center = apply(np.array([r.get("center", [0.0, 0.0, 0.0]) for r in rows]), tr)
        dist = np.linalg.norm(center[:, :2] - gt[:, :2], axis=1)
        out[split] = {
            "n": len(gt),
            "accepted": int(valid.sum()),
            "correct": int((valid & (node(center) == node(gt))).sum()),
            "near": int((valid & (dist < 0.25)).sum()),
            "gross": int((valid & (dist > 2)).sum()),
            "error": pct(dist[valid]) if valid.any() else None,
        }
        np.savez(
            E / f"{tag}_{split}.npz",
            center=center,
            valid=valid,
            err=dist,
            pred=node(center),
            target=node(gt),
        )
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    for name in sys.argv[2:]:
        result = {"local": local, "map": map_score}[mode](name)
        print(D.name, name, result, flush=True)
        (E / f"{mode}_{name}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
