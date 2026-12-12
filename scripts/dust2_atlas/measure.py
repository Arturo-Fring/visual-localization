"""Ошибка поверхностей, срезов и восстановления пропущенных поз по отложенным данным."""

import json
import sys

import cv2
import numpy as np
from common import D, apply
from grid_score import stats
from layers import field
from score import GT, E, pct, reg, rotation
from space import axes, grid


def reference():
    a = dict(np.load(D / "clean/sparse.npz"))
    ok = a["valid"]
    T = a["T"][ok]
    tr, _, _ = reg(T, a["ids"][ok])
    s, r, t = tr
    origin, B, pitch = axes(T)
    ref = E / "slice.npz"
    if not ref.exists():
        ids = np.arange(4, len(GT), 8)
        g = GT[ids]
        poses = np.concatenate(
            [r @ rotation(g), ((g[:, :3] - t) @ r.T / s)[:, :, None]], axis=2
        )

        def stream():
            for i in ids:
                z = np.load(E / "z" / f"{i:05}.npy").astype("f") / s
                yield z, np.ones_like(z)

        xy, votes = grid(poses, stream(), origin, B, pitch)
        np.savez(ref, xy=xy, votes=votes)
    data = np.load(ref)
    return data["xy"], data["votes"], tr, pitch


def measure(method, refxy, refvotes, tr, pitch):
    data = np.load(D / ("bridge_" + method) / "sparse.npz")
    ids = data["ids"]
    T = data["T"]
    ok = data["valid"]
    extra = ok & ~data["anchor"]
    delta = np.linalg.norm(apply(T[:, :, 3], tr) - GT[ids, :3], axis=1)
    result = {
        "extra": int(extra.sum()),
        "added_error": pct(delta[extra]) if extra.any() else [],
        "added_gross": int((delta[extra] > 1).sum()),
        "pitch": tr[0] * pitch,
    }
    for q in [0, 0.5, "mv1", "mv3"]:
        if not (D / f"cells_{method}_{q}.npz").exists():
            continue
        g = np.load(D / f"cells_{method}_{q}.npz")
        result[str(q)] = stats(g["xy"], g["votes"], refxy, refvotes)
    loss = []
    for i in ids[ok]:
        z, c = field(method, i)
        gt = np.load(E / "z" / f"{i:05}.npy").astype("f")[::3, ::3]
        z = cv2.resize(z, (480, 360))[::3, ::3] * tr[0]
        c = cv2.resize(c, (480, 360))[::3, ::3]
        valid = (gt > 0.25) & (gt < 15) & np.isfinite(z) & (z > 0)
        high = valid & (c >= np.median(c))
        if not valid.any():
            continue
        rel = np.abs(gt - z) / np.maximum(gt, 0.001)
        loss.append(
            [
                i,
                rel[valid].mean(),
                rel[high].mean() if high.any() else np.nan,
                high.sum() / valid.sum(),
                (rel[valid] < 0.1).mean(),
            ]
        )
    loss = np.array(loss)
    np.savetxt(E / f"surface_{method}.csv", loss, delimiter=",")
    result["depth"] = np.nanmean(loss[:, 1:], 0).tolist()
    result["depth_core"] = np.nanmean(
        loss[np.isin(loss[:, 0], ids[data["anchor"]]), 1:], 0
    ).tolist()
    (E / f"layer_{method}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        method,
        result["extra"],
        result["added_error"],
        result["depth"],
        [
            (
                result[k]["false_clear"],
                round(result[k]["recall"], 3),
                round(result[k]["wall_near"], 3),
            )
            for k in ["0", "0.5"]
        ],
        flush=True,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    ref = reference()
    for method in sys.argv[1:]:
        measure(method, *ref)
