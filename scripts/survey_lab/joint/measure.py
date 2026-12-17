"""После записи предсказаний переводит их в контрольные координаты."""

import json

import numpy as np
from evaluate import truth
from sensors import DUST, B, Sensor
from vision import angle


def actual(f, ids):
    if f.site == "dust":
        return np.array(
            [
                json.loads(
                    (
                        DUST.parent
                        / "simulation/evaluation"
                        / (f.files[i].parent.name + ".json")
                    ).read_text()
                )["T_world_optical"]
                for i in ids
            ]
        )
    if f.site == "office2":
        ids = np.array(ids) * 4
    return truth(f, ids)


def error(T):
    return float(np.linalg.norm(T[:3, 3])), float(angle(T))


def quant(x):
    return np.percentile(x, [50, 90], axis=0).round(5).tolist() if len(x) else []


def values(rows):
    a = np.asarray(rows).reshape(-1, 2)
    return {
        "n": len(a),
        "bad": int(((a[:, 0] > 0.5) | (a[:, 1] > 20)).sum()),
        "tight": int(((a[:, 0] <= 0.05) & (a[:, 1] <= 3)).sum()),
        "q": quant(a),
    }


def dense(site):
    f = Sensor(site)
    ids = f.survey()
    poses = dict(zip(ids, actual(f, ids)))
    rows = [
        json.loads(line)
        for line in (B / (site + "-dense.jsonl")).read_text().splitlines()
    ]
    result = []
    bad = []
    for r in rows:
        i, j = r["i"], r["j"]
        if not r["ok"]:
            continue
        d, a = error(np.linalg.inv(poses[j]) @ poses[i] @ r["T"])
        if d > 0.1 or a > 5:
            bad.append(
                [i, round(d, 2), round(a, 2), r["mode"], r["n"], round(r["score"], 2)]
            )
        result.append((d, a))
    print(
        site,
        len(rows),
        values(result),
        bad[:22],
        "lost",
        [r["i"] for r in rows if not r["ok"]][:25],
    )


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:]:
        dense(s)
