"""Ground truth is read only after RGB decisions have been made."""

import json
import sys

import numpy as np
from infer import infer
from inputs import ROOT, Frames, closest
from scipy.spatial.transform import Rotation
from vision import angle


def truth(frames, ids):
    if frames.tum:
        gt = np.loadtxt(frames.base / "groundtruth.txt")
        rows = gt[[closest(frames.times[i], gt[:, 0]) for i in ids]]
        assert np.max(abs(rows[:, 0] - frames.times[ids])) < 0.12
        xyz = rows[:, 1:4]
        R = Rotation.from_quat(rows[:, 4:]).as_matrix()
    elif frames.site == "chess" or frames.site.startswith("stairs"):
        return np.array(
            [np.loadtxt(frames.base / f"frame-{i:06}.pose.txt") for i in ids]
        )
    else:
        p = np.load(
            frames.base / "eval" / ("poses.npy" if frames.query else "survey.npy")
        )[ids]
        xyz = p[:, :3]
        yaw, pitch = p[:, 3:].T
        c, s = np.cos(yaw), np.sin(yaw)
        a, b = np.cos(pitch), np.sin(pitch)
        R = np.stack(
            [np.c_[s, -c, s * 0], np.c_[-c * b, -s * b, -a], np.c_[a * c, a * s, -b]],
            axis=-1,
        )
    T = np.tile(np.eye(4), (len(ids), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = xyz
    return T


def align(a, b):
    x, y = a[:, :3, 3], b[:, :3, 3]
    u, _, v = np.linalg.svd((y - y.mean(0)).T @ (x - x.mean(0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    T = np.eye(4)
    T[:3, :3] = u @ v
    T[:3, 3] = y.mean(0) - T[:3, :3] @ x.mean(0)
    return T @ a


def evaluate(path):
    report = infer(path)
    site = report["site"]
    m = dict(np.load(path.parent / "map.npz"))
    frames = Frames(site)
    base = truth(frames, m["ids"])
    foreign = report["mode"] == "foreign"
    query = (
        [None] * len(report["rows"])
        if foreign
        else truth(
            Frames(
                site,
                True,
                report["mode"] if report["mode"] in ("new", "door", "chair") else None,
            ),
            [r["i"] for r in report["rows"]],
        )
    )
    survey_ids = frames.survey(report["variant"] == "partial")
    if report["variant"] in ("variable", "fixed", "schedule", "no_turn"):
        survey_ids = [i for k, i in enumerate(survey_ids) if k % 11 not in (4, 8)]
    survey = truth(frames, survey_ids)
    if report["variant"] == "thin":
        survey = survey[::3]
    disconnected = np.max(m.get("component", 0)) > 0
    poses = align(m["poses"], base)
    raw = align(m["raw"], base)
    errors = {}
    for name, p in [("map", poses), ("chain", raw)]:
        errors[name] = np.percentile(
            np.linalg.norm(p[:, :3, 3] - base[:, :3, 3], axis=1), [50, 90]
        ).tolist()
    for r, q in zip(report["rows"], query):
        if q is None:
            r.update(known=-1, truth=None, gt=None)
            continue
        distance = np.linalg.norm(survey[:, :3, 3] - q[:3, 3], axis=1).min()
        r["known"] = 1 if distance <= 1 else (-1 if distance > 1.5 else 0)
        r["truth"] = int(np.linalg.norm(base[:, :3, 3] - q[:3, 3], axis=1).argmin())
        r["gt"] = q.tolist()
        for d in r["decisions"].values():
            j = d["j"]
            for name, mats in [("local", base), ("world", poses), ("raw", raw)]:
                delta = np.linalg.inv(q) @ mats[j] @ d["T"]
                d[name] = [float(np.linalg.norm(delta[:3, 3])), float(angle(delta))]
    summary = {
        "errors": None if disconnected else errors,
        "bytes": report["bank_bytes"],
        "refs": len(report["refs"]),
        "setup": report["setup"],
    }
    rows = report["rows"]
    summary.update(
        total=len(rows),
        known=sum(r["known"] == 1 for r in rows),
        unknown=sum(r["known"] == -1 for r in rows),
        globals=sum(r["global_search"] for r in rows),
        attempts=np.mean([len(r["attempts"]) for r in rows]),
        ms=np.percentile(
            [
                1000
                * (
                    r["features"]
                    + r["search"]
                    + (0 if "logged" in r else r["decision_seconds"])
                )
                for r in rows
            ],
            [50, 95],
        ).tolist(),
    )
    for method in ["retrieval", "isolated", "local", "global", "graph", "stream"]:
        accepted = [r for r in rows if method in r["decisions"]]
        known = [r for r in accepted if r["known"] == 1]
        decisions = [r["decisions"][method] for r in known]

        def hits(key, decisions=decisions):
            return sum(d[key][0] <= 0.5 and d[key][1] <= 20 for d in decisions)

        summary[method] = {
            "accepted": len(accepted),
            "known_answers": len(known),
            "addresses": sum(
                r["decisions"][method]["address"] == r["truth"] for r in known
            ),
            "local": hits("local"),
            "world": None if disconnected else hits("world"),
            "raw": None if disconnected else hits("raw"),
            "gross": sum(d["local"][0] > 2 or d["local"][1] > 60 for d in decisions),
            "false": sum(r["known"] == -1 for r in accepted),
        }
    report["summary"] = summary
    path.with_suffix(".scored.json").write_text(json.dumps(report, allow_nan=False))
    path.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2))
    print(
        path,
        summary["known"],
        summary["unknown"],
        [
            summary[k]["addresses"]
            for k in ("isolated", "local", "global", "graph", "stream")
        ],
        summary["stream"],
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        evaluate(ROOT / (job + ".json"))
