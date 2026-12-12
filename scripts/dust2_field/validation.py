"""Проверки разделения и фактического исполнения плана. Никаких коррекций карты."""

import hashlib
import json

import cv2
import numpy as np
from cache_guard import numbered
from field_data import BASE, EXTENDED, FINAL, REPEAT, ROUND, D, H, N, P
from scipy.spatial import cKDTree
from strategy import METHODS


def audit_key(folder, current):
    if folder.parent == current:
        return folder.name
    prefixes = {BASE: "first_", REPEAT: "second_", EXTENDED: "third_"}
    return prefixes.get(folder.parent.parent, "") + folder.name


def validate():
    all_hash = set()
    out = {}
    for folder in [
        P / "probes",
        *([] if FINAL else [P / "survey"]),
        *[
            r / D.name / f
            for r in (BASE, REPEAT, EXTENDED)[: ROUND - 1]
            for f in ("probes", "survey")
        ],
        D / "rgb",
        D / "queries",
        *[H / k for k in ("shots", "sight", "passes", "offset", "reserve")],
    ]:
        files = (
            numbered(folder, N)
            if folder == P / "probes"
            else sorted(folder.glob("*.png"))
        )
        seen = set()
        h = hashlib.sha256()
        for file in files:
            frame = cv2.imread(str(file))
            assert frame.shape == (360, 480, 3)
            key = hashlib.sha256(frame).digest()
            seen.add(key)
            h.update(key)
        if folder == P / "probes":
            assert len(seen) == N
            all_hash = seen
        else:
            assert not seen.intersection(all_hash)
        key = audit_key(folder, P)
        assert key not in out, f"Две выборки с одинаковым ключом {key}"
        out[key] = [len(files), len(seen), h.hexdigest()]
    queries = np.load(P / "eval/probes.npz")["poses"]
    for r in (BASE, REPEAT, EXTENDED)[: ROUND - 1]:
        prev = np.load(r / D.name / "eval/probes.npz")["poses"]
        gap = cKDTree(prev[:, :2]).query(queries[:, :2])[0].min()
        assert gap >= 0.2 - 1e-8
        out[r.name + "_min_gap"] = float(gap)
    if FINAL:
        ref = np.load(D / "eval/plan.npz")["poses"]
        assert cKDTree(ref[:, :2]).query(queries[:, :2])[0].min() >= 0.35 - 1e-8
        (P / "eval/audit.json").write_text(json.dumps(out, indent=2) + "\n")
        print(P, "Проверено", len(queries))
        return
    extra = np.load(P / "eval/survey.npz")["poses"]
    ref = np.load(D / "eval/plan.npz")["poses"]
    assert len(queries) == N and len(extra) == out["survey"][0]
    dist = cKDTree(np.vstack([ref, extra])[:, :2]).query(queries[:, :2])[0]
    np.save(P / "eval/separation.npy", dist)
    out["separation"] = np.percentile(dist, [0, 25, 50, 75, 100]).tolist()
    out["remote"] = int((dist >= 0.3).sum())
    cfg = np.load(H / "eval/physical.npz")
    out["survey_checks"] = {}
    received = np.load(P / "received.npz")
    for mode in METHODS:
        files = received[mode]
        a = np.load(P / f"poses_{mode}.npz")
        e = np.linalg.norm(
            a["cam"][::2, :2] @ cfg["rot"] * cfg["scale"]
            + cfg["translation"]
            - extra[a["ids"][::2], :2],
            axis=1,
        )
        orig = cKDTree(ref[:, :2]).query(extra[files[files[:, 0] >= 0, 0], :2])[0]
        out["survey_checks"][mode] = {
            "attempts": len(files),
            "feasible": int((files[:, 0] >= 0).sum()),
            "registered": len(e),
            "median_err": float(np.median(e)),
            "gross": int((e > 2).sum()),
            "new_35": int((orig >= 0.35).sum()),
            "median_offset": float(np.median(orig)),
        }
    (P / "eval/audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        P,
        out["remote"],
        [(k, v["registered"], v["gross"]) for k, v in out["survey_checks"].items()],
    )


if __name__ == "__main__":
    validate()
