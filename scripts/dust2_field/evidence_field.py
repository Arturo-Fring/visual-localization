"""Экспорт чисел, фактического плана и контрольных сумм без тяжёлых банков."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from field_data import BASE, FINAL, METHODS, ROOT, ROUND, SITES, THIRD, N
from scipy.spatial import cKDTree

DEST = Path("docs/lab_evidence/dust2-field")
if ROUND > 1:
    DEST = DEST / f"round{ROUND}"


def signature(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(file, data):
    file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def live(p):
    rows = [json.loads(line) for line in (p / "live.jsonl").read_text().splitlines()]
    result = np.array([v.get("xy", [np.nan, np.nan]) for v in rows])
    assert len(rows) == N
    xy = np.load(p / "sequences.npz")["rotate_single"]
    np.testing.assert_allclose(result, xy, atol=1e-6, equal_nan=True)
    h = ROOT.parent / "topology" / p.name
    labels = np.load(h / "regions.npz")["labels"]
    mask = labels >= 0
    snap = cKDTree(np.argwhere(mask) * 0.1 + np.load(h / "frame.npz")["origin"])
    d, i = snap.query(np.nan_to_num(xy))
    pred = np.where((d <= 0.25) & np.isfinite(xy[:, 0]), labels[mask][i], -1)
    actual = np.array([-1 if v["place"] is None else v["place"] for v in rows])
    np.testing.assert_array_equal(pred, actual)
    return {
        "frames": len(rows),
        "max_delta": float(np.nanmax(abs(result - xy))),
        "places": int((pred >= 0).sum()),
        "reserve": sum(r.get("source") == "reserve" for r in rows),
    }


def export(site):
    p = ROOT / site
    dest = DEST / site
    dest.mkdir(parents=True, exist_ok=True)
    required = ["eval/probes.npz", "base.json", "sequences.npz"]
    if FINAL:
        required += ["passive.rrd", "live.jsonl"]
        result = live(p)
        print(site, result)
        write(dest / "live.json", result)
    else:
        required += [
            "actions.npz",
            "features.npz",
            "received.npz",
            "groups.npz",
            "eval/errors.npz",
            "eval/survey.npz",
            "localizability.rrd",
            "forecast3.npz" if THIRD else "forecast2.npz",
        ]
        a = np.load(p / "actions.npz")
        received = np.load(p / "received.npz")
        t = np.load(p / "features.npz")
        forecast = np.load(p / ("forecast3.npz" if THIRD else "forecast2.npz"))[
            "full_trees"
        ]
        prev = np.load(BASE / site / "forecast2.npz")["full_trees"]
        err = np.load(p / "eval/errors.npz")
        with (dest / "actions.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "method",
                    "rank",
                    "x_m",
                    "y_m",
                    "yaw_deg",
                    "second_deg",
                    "p_first",
                    "p_second",
                    "gain",
                    "rgb_a",
                    "rgb_b",
                    "registered",
                ]
            )
            for mode in METHODS:
                required += [f"new_{mode}_1.npz", f"poses_{mode}.npz"]
                data = np.load(p / f"poses_{mode}.npz")
                assert len(a[mode]) == len(a["rotate"])
                assert len(np.unique(a[mode][:, 0])) == len(a[mode])
                primary = np.isfinite(err["pnp"])
                np.testing.assert_array_equal(
                    err[f"pnp_{mode}_1"][primary], err["pnp"][primary]
                )
                source = (
                    np.load(BASE / site / "actions.npz")
                    if not THIRD
                    else np.load(BASE.with_name("field-second") / site / "actions.npz")
                )
                for k, (i, j, b) in enumerate(a[mode]):
                    yaw = t["angles"][[j, b]]
                    assert np.cos(yaw[0] - yaw[1]) <= 0.5 + 1e-8
                    v = a[mode + "_gain"][k]
                    if THIRD and mode not in ("rim", "rim_move"):
                        score = prev[source[mode][k, 0], [j, b]]
                    else:
                        score = forecast[i, [j, b]]
                    writer.writerow(
                        [
                            mode,
                            k + 1,
                            *t["centers"][i, :2].round(5),
                            *np.degrees(yaw).round(3),
                            *score.round(5),
                            round(v, 5) if np.isfinite(v) else "",
                            *received[mode][k],
                            int(k in data["order"]),
                        ]
                    )
        groups = np.load(p / "groups.npz")
        write(dest / "parents.json", {k: v.tolist() for k, v in groups.items()})
    required += [f"rescue_{mode}_1.json" for mode in METHODS]
    write(dest / "sha256.json", {name: signature(p / name) for name in required})
    for file in sorted((p / "eval").glob("*.json")):
        result = json.loads(file.read_text())
        if file.name == "audit.json":
            assert result["probes"][:2] == [N, N]
        write(dest / file.name, result)


def stream_pairs():
    # После обмена хвостами две записи зависят друг от друга. Держим такую пару вместе.
    rng = np.random.default_rng(815411)
    data = {}
    for site in ("court", "vault"):
        p = ROOT / site
        z = np.load(p / "eval/probes.npz")
        h = BASE.parent / "topology" / site
        origin = np.load(h / "frame.npz")["origin"]
        inside = (
            np.load(h / "regions.npz")["labels"][
                tuple(np.rint((z["xy"] - origin) / 0.1).astype(int).T)
            ]
            >= 0
        )
        rows = json.loads((p / "eval/stream.json").read_text())["report"]
        data[site] = (rows, inside.reshape(-1, 150).sum(1))
    report = {}
    for a, b in [
        ("rotate_single", "base_single"),
        ("rotate_single", "turn_cover_single"),
        ("rotate_graph", "rotate_short"),
        ("rotate_gsvp", "rotate_g"),
        ("rotate_veto_graph", "rotate_single"),
    ]:
        for tag in ("pass", "bad"):
            total = np.zeros(2)
            sims = np.zeros((10000, 2))
            for site, (rows, ins) in data.items():
                diff = np.subtract(rows[a][tag], rows[b][tag])
                pairs = (
                    [[0, 5], [1, 4], [2, 3]]
                    if site == "court"
                    else [[0, 5], [1, 3], [2, 4]]
                )
                sample = np.column_stack(
                    [diff, ins if tag == "pass" else np.full(8, 150)]
                )
                total += sample.sum(0)
                for part in (sample[pairs].sum(1), sample[6:]):
                    sims += part[
                        rng.integers(len(part), size=(len(sims), len(part)))
                    ].sum(1)
            report[a + "-" + b + "_" + tag] = [
                float(total[0] / total[1]),
                *np.quantile(sims[:, 0] / sims[:, 1], [0.025, 0.975]).tolist(),
            ]
    write(DEST / "paired.json", report)


if __name__ == "__main__":
    for s in SITES if ROUND == 1 else SITES[1:]:
        export(s)
    if FINAL:
        stream_pairs()
    else:
        write(DEST / "paired.json", json.loads((ROOT / "paired.json").read_text()))
