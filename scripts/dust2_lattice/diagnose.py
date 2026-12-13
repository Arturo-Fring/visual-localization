"""Доступность правильной позы, непрерывные интервалы восстановления и стоимость."""

import hashlib
import json

import numpy as np
from inference import Z, data, select, target
from score_graph import variants
from sequence_graph import MAPS, SOURCES, schedule


def percentiles(x):
    return np.percentile(x, [50, 95, 100], axis=0).tolist()


def profile():
    live = list(map(json.loads, (Z / "live.jsonl").read_text().splitlines()))
    assert len(live) == 450
    _, m, _ = data("repeat")
    v = np.load(Z / "repeat/reliability.npz")
    j, p = v["soft"][: len(live)].T
    sel = m[np.arange(len(live)), j.astype(int)]
    errors = []
    for row, h, prob in zip(live, sel, p, strict=True):
        assert (row["map"], row["place"]) == (
            (MAPS[int(h[1])], h[4]) if prob >= 0.8 else (None, None)
        )
        if prob >= 0.8:
            np.testing.assert_allclose(row["xy"], h[2:4], atol=1e-5)
        errors.append(abs(row["confidence"] - prob))
    parts = {}
    for tag in SOURCES["repeat"]:
        folder = Z / tag
        pairs = [
            np.load(f)["ms"] for f in sorted((folder / "matches").glob("?????.npz"))
        ]
        parts[tag] = {
            "local_match": percentiles(pairs),
            "geometry": percentiles(
                [r["ms"] for r in json.loads((folder / "geometry.json").read_text())]
            ),
            "appearance_mean": float(np.load(folder / "appearance.npz")["ms"]),
        }
    return {
        "model_sha256": hashlib.sha256((Z / "online.npz").read_bytes()).hexdigest(),
        "live_equal": len(live),
        "live_accepted": sum(r["map"] is not None for r in live),
        "max_delta": max(errors),
        "live_ms": percentiles([r["ms"] for r in live]),
        "batch_ms": parts,
        "links_ms": percentiles(np.load(Z / "repeat/ms.npy")),
        "flow_ms": json.loads((Z / "repeat/paths_report.json").read_text())["flow"][
            "ms"
        ],
        "risk_ms": float(v["soft_ms"]),
    }


def intervals(inside, cut, dt, hit):
    # Не приписываем фильтру ожидание, пока робот физически находится вне маски.
    starts = np.flatnonzero(inside & (cut | ~np.roll(inside, 1)))
    ends = np.flatnonzero(inside & np.roll(cut | ~inside, -1))
    delays = []
    for a, b in zip(starts, ends, strict=True):
        assert b >= a
        ok = np.flatnonzero(hit[a : b + 1])
        delays.append(
            [
                int(a),
                int(b),
                float(dt[a + 1 : a + 1 + ok[0]].sum()) if len(ok) else None,
            ]
        )
    return delays


def study(split):
    _, m, dt = data(split)
    y, d = target(split, m)
    inside = y[:, 3] >= 0
    mask = (m[:, :, 0] > 0) & (m[:, :, 9] >= 0)
    good = (m[:, :, 4] == y[:, 3, None]) & (d <= 0.25) & mask
    possible = good.any(1)
    oracle = {
        key: int((good & select(m, key)).any(1).sum())
        for key in ("pair", "cov", "dist", "flat", "one", "flow")
    }
    cut = np.array(
        [
            i == 0 or clip[i - 1] != (tag, n - 1)
            for clip in schedule(split)
            for i, (tag, n) in enumerate(clip)
        ]
    )
    ids = np.arange(len(y))
    out = {}
    for name, j, p in variants(split):
        if name not in (
            "strict",
            "neg_flow",
            "risk_soft",
            "risk_single",
            "risk_sequential",
            "post_pair_hard",
        ):
            continue
        issued = (p >= 0.8) & mask[ids, j]
        ok = good[ids, j] & issued
        gross = issued & (d[ids, j] > 2)
        gaps = intervals(inside, cut, dt, ok)
        out[name] = {
            "episodes": len(gaps),
            "immediate": sum(t == 0 for _, _, t in gaps),
            "censored": sum(t is None for _, _, t in gaps),
            "delayed": [r for r in gaps if r[2] != 0],
            "miss_without_candidate": int((inside & ~possible).sum()),
            "miss_with_candidate": int((possible & ~ok).sum()),
            "rejected_correct_leader": int((good[ids, j] & ~issued).sum()),
            "gross_rows": np.flatnonzero(gross).tolist(),
            "gross_by_clip": gross.reshape(-1, 150).sum(1).tolist(),
        }
    focus = (
        [134, 2784, 2901]
        if split == "test"
        else [633, 639, 1277, 1281, 1282, 1284, 1307]
    )
    main = "risk_soft" if split == "repeat" else "neg_flow"
    _, j, p = next(r for r in variants(split) if r[0] == main)
    examples = {}
    for i in focus:
        h = m[i, j[i]]
        examples[str(i)] = {
            "truth": y[i, [0, 3]].tolist(),
            "leader": h[[1, 4]].tolist(),
            "age": int(h[6]),
            "support": int(h[0]),
            "available": int(good[i].sum()),
            "delta": float(d[i, j[i]]) if np.isfinite(d[i, j[i]]) else None,
            "confidence": float(p[i]),
        }
    return {"oracle": oracle, "analysis": out, "examples": examples}


if __name__ == "__main__":
    report = {s: study(s) for s in ("test", "repeat")}
    report["profile"] = profile()
    (Z / "diagnosis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
