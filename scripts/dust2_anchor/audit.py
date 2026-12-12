"""Проверки независимости и сводка. Запуск только после записи прогнозов."""

import json
from collections import Counter

import numpy as np
from features import sha256
from live import Gate
from memory import Reachable
from score import OUT, load


def stats(truth, pred):
    assert len(truth) == len(pred)
    return {
        "n": len(truth),
        "correct": sum(t["node"] == a["node"] for a, t in zip(pred, truth)),
        "answered": sum(a["node"] >= 0 for a in pred),
        "gross": sum(
            int(np.linalg.norm(np.subtract(t["center"][:2], a["center"][:2])) > 2)
            for t, a in zip(truth, pred)
            if a["node"] >= 0
        ),
    }


def audit():
    m = load("map")
    xyz = np.array(m["xyz"])
    ref = xyz[m["stations"]]
    assert len(m["stations"]) == 72 and len(m["centers"]) == 56
    hashes = set()
    for name in ["survey", "dev", "test", "drive", "cross", "extra"]:
        records = load(name + "_hashes")
        assert len(records) == len(list((OUT / name).glob("*.png")))
        for row in records:
            assert sha256(OUT / name / row[0]) == row[1]
            assert row[1] not in hashes
            hashes.add(row[1])
            if name == "survey":
                assert sha256((OUT / name / row[0]).with_suffix(".npy")) == row[2]
            if len(row) > 3:
                assert (
                    sha256(OUT / (name + "_stress") / row[0]) == row[3]
                    and row[3] not in hashes
                )
                hashes.add(row[3])
    dev = load("dev_truth")
    test = load("test_truth")
    edges = {tuple(sorted(q["edge"])) for q in dev + test}
    assert len(edges) == len(dev) + len(test) == 880
    for q in dev + test:
        assert np.linalg.norm(ref[:, :2] - q["center"][:2], axis=1).min() >= 0.55
        assert (
            m["labels"][np.linalg.norm(xyz[:, :2] - q["center"][:2], axis=1).argmin()]
            == q["node"]
        )
    result = {
        "hashes": len(hashes),
        "edges": len(edges),
        "sep": np.percentile([q["sep"] for q in test], [0, 50, 100]).tolist(),
    }
    live = load("live")
    pred = load("final_full_test")
    result["live"] = stats(test, live)
    result["diff"] = sum(a["node"] != b["node"] for a, b in zip(live, pred))
    result["latency_ms"] = np.percentile(
        [a["elapsed_ms"] for a in live], [50, 95, 100]
    ).tolist()
    result["decisions"] = dict(Counter(p["decision"] for p in pred))
    represented = set(np.array(m["labels"])[m["stations"]])
    for key, mask in [
        ("without_station", [t["node"] not in represented for t in test]),
        ("far", [t["sep"] >= 1.5 for t in test]),
    ]:
        result[key] = stats(
            [a for a, b in zip(test, mask) if b], [a for a, b in zip(pred, mask) if b]
        )
    result["metrics"] = {}
    for path in sorted(OUT.glob("*_metrics.json")):
        s = json.loads(path.read_text())
        result["metrics"][path.stem[:-8]] = {
            k: v for k, v in s.items() if k not in ("errors", "by_place", "ms")
        }
    drive = load("drive_truth")
    raw = load("final_full_drive")
    seq = []
    for a, t in zip(raw, drive):
        if t["step"] == 0:
            gate = Gate()
        seq.append(gate.step(a))
    (OUT / "gate_full_drive.json").write_text(json.dumps(seq))
    result["gate"] = stats(drive, seq)
    result["routes"] = []
    for i in range(3):
        q, p, g = map(
            list,
            zip(*[(t, a, b) for t, a, b in zip(drive, raw, seq) if t["route"] == i]),
        )
        result["routes"].append(
            {
                "route": i,
                "last_s": q[-1]["s"],
                "single": stats(q, p),
                "gate": stats(q, g),
            }
        )
    result["memory"] = {}
    for name in ["drive", "extra"]:
        q = load(name + "_truth")
        raw = load("final_full_" + name)
        filtered = []
        for t, a in zip(q, raw):
            if t["step"] == 0:
                memory = Reachable(m)
            filtered.append(memory.step(a))
        result["memory"][name] = {"raw": stats(q, raw), "filtered": stats(q, filtered)}
        (OUT / ("memory_full_" + name + ".json")).write_text(json.dumps(filtered))
    result["transfer"] = {}
    for name in [
        "v2clean_full_cross",
        "x2clean_full_cross",
        "spraw_full_cross",
        "spclean_full_cross",
        "spblur_full_cross",
        "glue_full_cross",
        "glue_full_archive",
        "base_full_archive",
    ]:
        q = load(name.split("_")[-1] + "_truth")
        p = load(name)
        result["transfer"][name] = stats(q, p)
        if name.startswith("glue"):
            accepted = [
                a if a["n"] >= 10 and a["thickness"] > 0.03 else {"node": -1} for a in p
            ]
            result["transfer"][name + "_checked"] = stats(q, accepted)
            (OUT / (name + "_checked.json")).write_text(json.dumps(accepted))
    for name in ["test", "test_stress", "drive"]:
        cm = np.zeros((56, 57), int)
        for t, a in zip(
            load(name.removesuffix("_stress") + "_truth"), load("final_full_" + name)
        ):
            cm[t["node"], a["node"]] += 1
        np.savetxt(OUT / (name + "_confusion.csv"), cm, fmt="%i", delimiter=",")
    result["model"] = load("model")
    result["source"] = {k: m[k] for k in ("audit", "bin", "gltf")}
    result["files"] = {
        p.name: sha256(p) for p in sorted(OUT.glob("*.json")) if p.name != "report.json"
    }
    (OUT / "report.json").write_text(json.dumps(result, indent=2))
    print(
        {
            k: v
            for k, v in result.items()
            if k not in ("files", "metrics", "model", "source")
        }
    )


if __name__ == "__main__":
    audit()
