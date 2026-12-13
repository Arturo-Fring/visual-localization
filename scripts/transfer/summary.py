"""Сводка независимых серий, интервалы по целым связанным проходам и ошибки."""

import json
import sys
from pathlib import Path

import numpy as np
from evaluate_transfer import load_replay, measures
from scipy.ndimage import distance_transform_edt
from workspace import KNOWN, ROOT, clips

EVIDENCE = Path("docs/lab_evidence/transfer")
SPLITS = ("test", "stress", "frontier")


def boundary(root, dec):
    # Диагностика после просмотра frontier. Положение не переносится внутрь маски.
    safe = dec.copy()
    for i, site in enumerate(KNOWN):
        h = root / "topology" / site
        lab = np.load(h / "regions.npz")["labels"]
        gap = distance_transform_edt(lab >= 0) * 0.1
        origin = np.load(h / "frame.npz")["origin"]
        rows = np.flatnonzero((dec[:, 0] == i) & (dec[:, 5] >= 0.8))
        xy = (dec[rows, 2:4] - origin) / 0.1
        ij = np.rint(xy).astype(int)
        # Нижняя граница до края ближайшей внешней клетки с учётом пикселизации.
        lower = (
            gap[tuple(ij.T)] - 0.1 * np.linalg.norm(xy - ij, axis=1) - np.sqrt(2) * 0.05
        )
        safe[rows[lower < 0.25], 5] = 0
    return safe


def stats(root, split):
    folder = root / split
    y = np.load(folder / "truth.npy")
    z = load_replay(folder)
    m = z["m"]
    pred = dict(np.load(folder / "predictions.npz"))
    report = json.loads((folder / "report.json").read_text())
    known = y[:, 3] >= 0
    n = len(y)
    assert n == len(clips(split)) * 120
    idx = np.array([i for block in clips(split) for _, i in block])
    dark = np.isin(idx // 120, [1, 6]) & (idx % 120 >= 53) & (idx % 120 < 68)
    possible = (
        (m[:, :, 0] > 0)
        & (m[:, :, 1] == y[:, None, 0])
        & (m[:, :, 9] >= 0)
        & (m[:, :, 4] == y[:, None, 3])
        & (np.linalg.norm(m[:, :, 2:4] - y[:, None, 1:3], axis=2) <= 0.25)
    )
    valid = m[:, :, 0] > 0
    available = possible.any(1)
    direct = (possible & (m[:, :, 6] == 0)).any(1)
    miss = known & ~available
    blank = ~valid.any(1)
    # Отсутствие наблюдений и правдоподобная, но неверная геометрия различаются.
    keys = {
        s: np.array(
            [
                len(np.load(p)["d"])
                for p in sorted((ROOT / split / s / "keys").glob("?????.npz"))
            ]
        )
        for s in {s for block in clips(split) for s, _ in block}
    }
    sift = np.array([keys[s][i] for block in clips(split) for s, i in block])
    failures = {
        "known": int(known.sum()),
        "missing": int(miss.sum()),
        "shutter": int((miss & dark).sum()),
        "no_pose": int((miss & blank).sum()),
        "under_six": int((miss & (sift < 6)).sum()),
        "incorrect_only": int((miss & ~blank).sum()),
        "only_temporal": int((known & available & ~direct).sum()),
        "median_keypoints_missing_present": [
            float(np.median(sift[k])) for k in (miss, known & available)
        ],
    }
    assert int((known & available).sum()) == sum(
        a["oracle"]["all"] for a in report["maps"].values()
    )
    result = {}
    for key in ("guard", "temporal"):
        pred[key + "_interior"] = boundary(root, pred[key])
    for key, v in pred.items():
        a = measures(y, v, z["dt"], split)
        if key in report["methods"]:
            assert a == report["methods"][key], key
        delays = [t for _, _, t in a["episodes"] if t is not None]
        issued = v[:, 5] >= 0.8
        dist = np.linalg.norm(v[:, 2:4] - y[:, 1:3], axis=1)
        close = issued & (dist <= 0.25) & (v[:, 0] == y[:, 0])
        ok = close & known & (v[:, 1] == y[:, 3])
        if key not in (
            "base",
            "rotate",
            "turn_cover",
            "turn_random",
            "HLoc",
            "SALAD",
            "Xu20Topo",
        ):
            assert not (ok & ~available).any()
        assert a["joint"] == int(ok.sum())
        row = {k: b for k, b in a.items() if isinstance(b, int)}
        row.update(
            episodes=len(a["episodes"]),
            recovered=len(delays),
            median_delay=float(np.median(delays)) if delays else None,
            p90_delay=float(np.percentile(delays, 90)) if delays else None,
            off_close=int((close & ~known).sum()),
            gross_frames=np.flatnonzero(
                issued & ((v[:, 0] != y[:, 0]) | (dist > 2))
            ).tolist()
            if key not in ("SALAD", "Xu20Topo")
            else [],
            per_group=np.bincount(idx // 120, weights=ok, minlength=10)
            .astype(int)
            .tolist(),
        )
        if key in ("temporal", "graph", "guard", "frame", "winner"):
            p = np.load(folder / "scores.npz")[key]
            best = p.argmax(1)
            selected = possible[np.arange(n), best] & (p.max(1) > 0)
            row.update(
                rejected_correct=int((known & selected & ~issued).sum()),
                lost_selection=int((known & available & ~selected).sum()),
            )
        result[key] = row
    draws = np.random.default_rng(411).integers(10, size=(10000, 10))
    contrasts = {}
    for left, right in [
        ("graph", "frame"),
        ("temporal", "frame"),
        ("temporal", "HLoc"),
        ("graph", "temporal"),
        ("guard", "graph"),
        ("edge", "outside"),
        ("alias", "uniform"),
        ("rotate", "turn_random"),
        ("turn_cover", "turn_random"),
    ]:
        diff = np.array(result[left]["per_group"]) - result[right]["per_group"]
        contrasts[left + "-" + right] = [
            int(diff.sum()),
            *np.percentile(diff[draws].sum(1), [2.5, 97.5]).tolist(),
        ]
    return {
        "maps": report["maps"],
        "seconds": report["seconds"],
        "failures": failures,
        "methods": result,
        "paired": contrasts,
        "timing_ms": report["timing_ms"],
        "xu_ms": np.percentile(np.load(folder / "xu20.npz")["ms"], [50, 95]).tolist(),
        "readback": json.loads((folder / "readback.json").read_text()),
    }


def live(mode):
    name = "live.jsonl" if mode == "guard" else "temporal.jsonl"
    rows = [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    p = np.load(ROOT / "finite/test/predictions.npz")[mode][np.r_[0:120, 1080:1200]]
    assert len(rows) == len(p) == 240
    same = 0
    for row, v in zip(rows, p, strict=True):
        if row["map"] is None:
            assert row["xy"] is None and row["place"] is None
            same += int(v[5] < 0.8)
        else:
            same += int(
                v[5] >= 0.8
                and row["map"] == KNOWN[int(v[0])]
                and row["place"] == v[1]
                and np.linalg.norm(row["xy"] - v[2:4]) < 0.01
            )
    return {
        "frames": len(rows),
        "ms": np.percentile([r["ms"] for r in rows], [50, 95]).tolist(),
        "issued": sum(r["map"] is not None for r in rows),
        "same_at_1cm": same,
    }


def main():
    report = {
        "live": {mode: live(mode) for mode in ("guard", "temporal")},
        "audit": json.loads((ROOT / "audit.json").read_text()),
    }
    for v in ("metric", "finite"):
        report[v + "_routes"] = json.loads((ROOT / v / "routes.json").read_text())
    for split in SPLITS:
        a = stats(ROOT / "finite", split)
        report[split] = a
        print(split, a["failures"], a["paired"]["temporal-HLoc"])
        for k in ("graph", "temporal", "guard", "guard_interior", "temporal_interior"):
            b = a["methods"][k]
            print(
                k,
                *[
                    b[name]
                    for name in (
                        "joint",
                        "gross",
                        "off",
                        "episodes",
                        "recovered",
                        "median_delay",
                        "p90_delay",
                    )
                ],
            )
    print(report["live"])
    out = json.dumps(report, indent=1, allow_nan=False) + "\n"
    if "--save" in sys.argv:
        (EVIDENCE / "combined.json").write_text(out)
    elif "--compare" in sys.argv:
        assert json.loads((EVIDENCE / "combined.json").read_text()) == report
    else:
        (ROOT / "combined.json").write_text(out)


if __name__ == "__main__":
    main()
