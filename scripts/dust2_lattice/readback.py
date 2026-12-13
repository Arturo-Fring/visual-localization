"""Проверка записанных кривых, координат, причин отказа и событий по файлу Rerun."""

import json
from pathlib import Path

import numpy as np
from rerun.experimental import RrdReader

Z = Path(".lab/dust2/lattice")


def read(split):
    p = Z / split
    m = np.concatenate([np.load(f)["m"] for f in sorted(p.glob("??.npz"))])
    y = np.load(p / "truth.npy")
    raw = np.load(p / "paths_output.npz")
    out = np.load(p / "reliability.npz")["soft"] if split == "repeat" else raw["flow"]
    w = raw["flow_weights"]
    selected = m[np.arange(len(y)), out[:, 0].astype(int)]
    accepted = (out[:, 1] >= 0.8) & (selected[:, 9] >= 0) & (selected[:, 0] > 0)
    wrong = accepted & ((selected[:, 1] != y[:, 0]) | (selected[:, 4] != y[:, 3]))
    maps = ("court", "vault")
    expected = {
        "/mass/" + s: (w * (m[:, :, 1] == i)).sum(1) for i, s in enumerate(maps)
    }
    expected.update(
        {
            "/mass/null": raw["flow_null"],
            "/confidence/decision": out[:, 1],
            "/confidence/error": wrong.astype(float),
        }
    )
    controls = np.load(p / "reliability.npz") if split == "repeat" else raw
    expected["/confidence/single"] = controls[
        "single" if split == "repeat" else "flat"
    ][:, 1]
    expected["/confidence/hard"] = controls["hard" if split == "repeat" else "one"][
        :, 1
    ]
    expected["/confidence/accepted"] = accepted.astype(float)
    recovered = {k: np.full(len(y), np.nan) for k in expected}
    count = {"xy": 0, "rays": 0, "links": 0, "pairs": 0}
    notes = {}
    r = RrdReader(str(p / "graph.rrd"))
    for c in r.store().stream():
        key = str(c.entity_path)
        b = c.to_record_batch()
        cols = b.schema.names
        if "кадр" not in cols:
            continue
        ix = b.column("кадр").to_numpy()
        if key in expected:
            assert np.isnan(recovered[key][ix]).all()
            recovered[key][ix] = np.array(
                b.column("Scalars:scalars").to_pylist()
            ).ravel()
        if "Points3D:positions" in cols and key.endswith("/hyp"):
            site = maps.index(key.split("/")[1])
            for i, coords in zip(
                ix, b.column("Points3D:positions").to_pylist(), strict=True
            ):
                ok = (m[i, :, 1] == site) & (m[i, :, 0] > 0)
                np.testing.assert_allclose(
                    np.array(coords)[:, :2], m[i, ok, 2:4], atol=2e-6
                )
                count["xy"] += len(coords)
        if key in ("/matches/rays", "/chain/links") and "LineStrips2D:strips" in cols:
            count[key.split("/")[-1]] += sum(
                len(a) for a in b.column("LineStrips2D:strips").to_pylist()
            )
        if key == "/matches/pair":
            count["pairs"] += len(ix)
        if key == "/why":
            for i, item in zip(
                ix, b.column("TextDocument:text").to_pylist(), strict=True
            ):
                notes[int(i)] = item[0].splitlines()[:5]
    for k, v in expected.items():
        np.testing.assert_allclose(recovered[k], v, atol=1e-8)
    np.testing.assert_allclose(
        sum(recovered["/mass/" + s] for s in (*maps, "null")), 1.0, atol=1e-8
    )
    assert len(notes) == count["pairs"] and min(count.values()) > 0
    bad = np.flatnonzero(recovered["/confidence/error"])
    assert all("ошибка адреса" in notes[i][2] for i in bad)
    longest = max(
        np.split(bad, np.where((np.diff(bad) > 1) | (bad[1:] % 150 == 0))[0] + 1),
        key=len,
    )
    count.update(ticks=len(m), wrong=len(bad), longest=longest.tolist())
    focus = [134, 2784, 2901] if split == "test" else [525, 1277, 1280, 1300]
    count["examples"] = {str(i): notes[i] for i in [*focus, *longest] if i in notes}
    print(split, {k: v for k, v in count.items() if k != "examples"})
    return count


if __name__ == "__main__":
    (Z / "readback.json").write_text(
        json.dumps(
            {s: read(s) for s in ("test", "repeat")}, ensure_ascii=False, indent=2
        )
        + "\n"
    )
