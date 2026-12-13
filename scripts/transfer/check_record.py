"""Чтение RRD обратно. Сверяем каждый такт с журналом и результатами оценщика."""

import json
import sys

import numpy as np
from rerun.experimental import RrdReader
from workspace import KNOWN, ROOT


def check(split):
    folder = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "metric") / split
    z = [dict(np.load(f)) for f in sorted(folder.glob("clip??.npz"))]
    m, w, null = [np.concatenate([v[k] for v in z]) for k in ("m", "w", "null")]
    y = np.load(folder / "truth.npy")
    pred = np.load(folder / "predictions.npz")
    out = pred["guard"]
    issued = out[:, 5] >= 0.8
    wrong = issued & (
        (out[:, 0] != y[:, 0])
        | (out[:, 1] != y[:, 3])
        | (np.linalg.norm(out[:, 2:4] - y[:, 1:3], axis=1) > 0.25)
    )
    expected = {
        "/mass/" + s: (w * (m[:, :, 1] == i)).sum(1) for i, s in enumerate(KNOWN)
    }
    expected["/mass/null"] = null
    for k in ("guard", "graph", "frozen"):
        expected["/confidence/" + k] = pred[k][:, 5]
    expected["/confidence/error"] = wrong.astype(float)
    seen = {k: np.full(len(y), np.nan) for k in expected}
    count = {"xy": 0, "rays": 0, "links": 0, "pairs": 0, "decision": 0, "output": 0}
    reader = RrdReader(str(folder / "analysis.rrd"))
    for chunk in reader.store().stream():
        key = str(chunk.entity_path)
        b = chunk.to_record_batch()
        cols = b.schema.names
        if "кадр" not in cols:
            continue
        ix = b.column("кадр").to_numpy()
        if key in expected:
            assert np.isnan(seen[key][ix]).all()
            seen[key][ix] = np.array(b.column("Scalars:scalars").to_pylist()).ravel()
        if "Points3D:positions" in cols and key.startswith("/track/"):
            k = KNOWN.index(key.split("/")[2])
            for i, coords in zip(
                ix, b.column("Points3D:positions").to_pylist(), strict=True
            ):
                if key.endswith("/кандидаты"):
                    sel = (m[i, :, 1] == k) & (m[i, :, 0] > 0)
                    np.testing.assert_allclose(
                        np.array(coords)[:, :2], m[i, sel, 2:4], atol=2e-6
                    )
                    count["xy"] += len(coords)
                if key.endswith("/выдача"):
                    assert issued[i] and out[i, 0] == k
                    np.testing.assert_allclose(
                        np.array(coords)[0, :2], out[i, 2:4], atol=2e-6
                    )
                    count["output"] += 1
        if key in ("/matches/rays", "/chain/links") and "LineStrips2D:strips" in cols:
            count[key.split("/")[-1]] += sum(
                len(a) for a in b.column("LineStrips2D:strips").to_pylist()
            )
        if key == "/matches/pair":
            count["pairs"] += len(ix)
        if key == "/decision":
            count["decision"] += len(ix)
    for k, v in expected.items():
        np.testing.assert_allclose(seen[k], v, atol=1.0e-7)
    np.testing.assert_allclose(w.sum(1) + null, 1, atol=1.0e-7)
    print(split, count)
    assert count["xy"] == (m[:, :, 0] > 0).sum() and count["output"] == issued.sum()
    assert count["pairs"] == count["decision"] == len(y) and min(count.values()) > 0
    (folder / "readback.json").write_text(json.dumps(count, indent=2) + "\n")


if __name__ == "__main__":
    check(sys.argv[1])
