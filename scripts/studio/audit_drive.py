"""Оценка после локализации. Содержит единственное совмещение запроса с контрольной картой."""

import gzip
import hashlib
import json
import sys

import numpy as np
from catalog import BASE, paths
from control import align, survey_truth
from profiles import CELL, read
from room_data import OLD, source
from scipy.spatial import cKDTree


def records(out):
    with gzip.open(out / "stream.jsonl.gz", "rt") as f:
        for i, row in enumerate(f):
            v = json.loads(row)
            assert i == v["i"]
            yield v


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extra(site):
    if site == "court":
        p = OLD.parent / "dust2/field/court"
        poses = np.load(p / "eval/survey.npz")["poses"]
    else:
        p = OLD / "finite/field" / site
        poses = np.load(p / "eval/supplement.npy")
    return p / "survey", poses


def reference(key, *, drive=True):
    _p, _out, mode, site = paths(key)
    r, t, _ = align(mode, site)

    def local(q):
        return np.c_[
            (q[:, :3] - t) @ r.T, q[:, 3] - np.arctan2(r[0, 1], r[0, 0]), q[:, 4]
        ]

    _folder, more = extra(site)
    cams = survey_truth(site)
    if not drive:
        return None, local(cams), local(more)
    q = np.load(BASE / "drives" / site / "eval/poses.npy")
    assert cKDTree(np.vstack([cams, more])).query(q)[0].min() > 1e-8
    assert np.max(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)) < 0.2
    assert np.max(abs(np.diff(q[:, 3]))) < 0.25
    return local(q), local(cams), local(more)


def check_images(site, rows):
    drive = BASE / "drives" / site
    q = [row["hash"] for row in rows]
    assert all(digest(drive / "rgb" / f"{i:05}.png") == h for i, h in enumerate(q))
    # Для прямого побитового сравнения декодируем PNG с разными уровнями сжатия.
    import cv2

    def rgb(path):
        image = cv2.imread(str(path))
        assert image.shape == (360, 480, 3)
        return hashlib.sha256(image.tobytes()).digest()

    known = {
        rgb(f)
        for folder in (source(site) / "rgb", extra(site)[0])
        for f in folder.glob("?????.png")
    }
    test = {rgb(f) for f in (drive / "rgb").glob("?????.png")}
    assert not test & known
    return len(known), len(test)


def evaluate(key, profile="base", verify=False):
    p, out, _mode, site = paths(key)
    folder, c, g = read(key, profile)
    a = np.load(p / "auto.npz")
    gt, _, _ = reference(key)
    cells = np.argwhere(g["labels"] >= 0)

    def locate(x):
        if not len(cells):
            return np.full(len(x), -1)
        gap, j = cKDTree(a["origin"] + cells * CELL).query(x[:, :2])
        return np.where(
            gap <= c["parameters"]["side"] / 2, g["labels"][tuple(cells[j].T)], -1
        )

    rows = []
    for row in records(out):
        pose = row["pose"]
        best = max(row["h"], key=lambda h: h["score"], default=None)
        ok = pose is not None
        assert ok == (best is not None and best["score"] >= 0.9)
        if ok:
            assert pose["xy"] == best["xy"] and best["site"] == pose["site"]
        rows.append(
            {
                "hash": row["hash"],
                "dt": row["dt"],
                "ms": row["ms"],
                "ok": ok,
                "other": ok and pose["site"] != site,
                "xy": pose["xy"] if ok and pose["site"] == site else [0, 0],
                "n": len(row["h"]),
            }
        )
    assert len(rows) == len(gt) == 1800
    dt = np.array([v["dt"] for v in rows])
    np.testing.assert_array_equal(dt, np.load(BASE / "drives" / site / "dt.npy"))
    xy = np.array([v["xy"] for v in rows])
    ok = np.array([v["ok"] for v in rows])
    other = np.array([v["other"] for v in rows])
    err = np.linalg.norm(gt[:, :2] - xy, axis=1)
    err[~ok | other] = np.nan
    pred = locate(xy)
    pred[~ok | other] = -1
    truth = locate(gt)
    true = (truth >= 0) & (pred == truth)
    summary = {
        "frames": len(gt),
        "seconds": float(dt.sum()),
        "length": float(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1).sum()),
        "refused": int((~ok).sum()),
        "other": int(other.sum()),
        "gross": int(((err > 2) | other).sum()),
        "xy_quantiles": np.percentile(err[np.isfinite(err)], [50, 90, 99]).tolist()
        if np.isfinite(err).any()
        else [],
        "known": int((truth >= 0).sum()),
        "correct": int(true.sum()),
        "addresses": int((pred >= 0).sum()),
        "outside": int(((truth < 0) & (pred >= 0)).sum()),
        "ms": np.percentile([v["ms"] for v in rows], [50, 90]).tolist(),
        "multi": int(sum(v["n"] > 1 for v in rows)),
    }
    if verify:
        summary["distinct_rgb"] = check_images(site, rows)
    np.savez(
        folder / "audit.npz",
        gt=gt,
        xy=xy,
        ok=ok,
        other=other,
        pred=pred,
        truth=truth,
        error=err,
        dt=dt,
    )
    (folder / "audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(key, profile, summary, flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        evaluate(key, verify=True)
