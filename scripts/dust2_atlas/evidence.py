"""Экспорт компактной проверяемой сводки, исходы отдельных запросов и окон."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(".lab/dust2/atlas")
EXPORT = Path("docs/lab_evidence/dust2-atlas")
SITES = ["mid", "court", "vault"]
FULL = ["pix", "vggt", "mapk", "da3"]
PILOT = ["map", "mslam", "msfm"]


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def windows(site):
    root = ROOT / site
    e = root / "eval"
    records = {
        k: np.loadtxt(e / f"{k}_windows.csv", delimiter=",", ndmin=2)
        for k in FULL + PILOT
    }
    ids = records["pix"][:, 0].astype(int)
    planned = ids[np.linspace(0, len(ids) - 1, 12, dtype=int)]
    lost = {}
    for tag, a in records.items():
        drops = {int(f.stem): int(f.read_text()) for f in (root / tag).glob("*.lost")}
        expected = planned if tag in PILOT else ids
        assert sorted([*drops, *a[:, 0]]) == list(expected)
        assert np.isfinite(a).all()
        lost[tag] = drops
    common = sorted(set.intersection(*(set(v[:, 0]) for v in records.values())))
    table = {k: a[np.isin(a[:, 0], common)] for k, a in records.items()}
    return records, table, lost


def summary(table):
    result = {}
    for k, data in table.items():
        result[k] = {
            "n": len(data),
            "rmse_median": np.median(data[:, 2]),
            "rmse_p95": np.percentile(data[:, 2], 95),
            "rotation_step": np.median(data[:, 8]),
            "scale_p05_p50_p95": np.percentile(data[:, 1], [5, 50, 95]).tolist(),
            "absrel": data[:, 4].mean(),
            "oracle": data[:, 5].mean(),
            "seconds_median": np.median(data[:, 9]),
        }
    return result


def report(site):
    root = ROOT / site
    e = root / "eval"
    info = {f.stem: json.loads(f.read_text()) for f in sorted(e.glob("*.json"))}
    records, table, lost = windows(site)
    info.update(common=summary(table), lost=lost)
    p = np.load(e / "plan.npz")
    q = p["queries"]
    mask = np.arange(0, len(p["poses"]), 8)
    gap = cKDTree(p["poses"][mask, :2]).query(q[:, :2])[0]
    with (EXPORT / f"{site}-windows.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "offset",
                "scale",
                "rmse",
                "angle",
                "absrel",
                "oracle",
                "top_half",
                "coverage",
                "rotation_step",
                "seconds",
                "common",
            ]
        )
        for k, r in records.items():
            for row in r:
                writer.writerow(
                    [
                        k,
                        int(row[0]),
                        *[f"{x:.7g}" for x in row[1:]],
                        int(row[0] in table[k][:, 0]),
                    ]
                )
    with (EXPORT / f"{site}-queries.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["split", "id", "key_gap", "method", "target", "place", "xy_error"]
        )
        for split in ["queries", "stress"]:
            for tag in [
                "loops",
                "rootclean",
                "fused",
                "clean",
                "clearnet",
                "dual",
                "joint",
                "rescue",
                "agree",
                "flat",
                "z_pix",
                "z_refine_pix",
                "z_mapk",
                "z_da3",
                "z_vggt",
                "loops_117",
                "clean_117",
            ]:
                with np.load(e / f"{tag}_{split}.npz") as a:
                    pred = np.where(a["valid"], a["pred"], -1)
                    assert len(pred) == len(q)
                    assert (
                        int(sum(pred == a["target"]))
                        == info["map_" + tag][split]["correct"]
                    )
                    for i, (target, label, d) in enumerate(
                        zip(a["target"], pred, a["err"], strict=True)
                    ):
                        writer.writerow(
                            [
                                split,
                                i,
                                round(gap[i], 4),
                                tag,
                                target,
                                label,
                                round(d, 5) if label >= 0 else "",
                            ]
                        )
    for tag in [
        "loops",
        "clean",
        "fused",
        "bridge_pix",
        "sl4",
        "sl4loops",
        "retry",
        "loops_117",
        "clean_117",
    ]:
        data = np.load(e / f"{tag}_aligned.npz")
        assert len(data["ids"]) == info["map_" + tag]["kept"]
        assert np.isfinite(data["error"]).all()
    cfg = json.loads((root / "clean/topology.json").read_text())
    (EXPORT / f"{site}-graph.json").write_text(
        json.dumps(cfg, separators=(",", ":")) + "\n"
    )
    info["closures"] = len(list((root / "closures").glob("*.npz")))
    write(EXPORT / f"{site}.json", info)
    return table


def pooled(tables):
    out = {}
    for k in FULL + PILOT:
        out[k] = np.vstack([t[k] for t in tables])
    return summary(out)


if __name__ == "__main__":
    EXPORT.mkdir(parents=True, exist_ok=True)
    tables = [report(s) for s in SITES]
    write(
        EXPORT / "matched.json", {"all": pooled(tables), "transfer": pooled(tables[1:])}
    )
