"""Оценка development после декодирования. Для ветвей RGB глубина запроса появляется только здесь."""

import sys
from collections import Counter

from base import E, csv, csvfile, np, out, read
from metrics import depth, score
from windows import root, sites


def assess(file):
    results = read(file)
    rows = []
    for lab, (site, n) in enumerate(zip(sites, ["query_01", "stereo_query"])):
        keys = read(out / site / "keys.json")
        P = np.load(root / site / "basis.npy") @ np.load(root / site / "aug.npz")["X"]
        timing = list(csv.DictReader((out / n / "frames.csv").open()))
        for r in results:
            if r["seq"] != n:
                continue
            a = r["answer"]
            h = r.get("leader")
            row = {
                k: r[k]
                for k in [
                    "seq",
                    "i",
                    "top",
                    "lab2",
                    "matches",
                    "branches",
                    "strongest",
                    "value",
                ]
            }
            row.update(
                room=a["map"] if a else "",
                source=a["source"] if a else "",
                ref=r.get("ref"),
                N=0,
                med=None,
                within=None,
                corr=h[20] if h else None,
                area=h[14] if h else None,
                inliers=a["inliers"] if a else 0,
                votes=a["support"] if a else 0,
                age=h[22] if h else None,
                dist=None,
            )
            stamp = timing[r["i"]]
            if (
                a
                and a["map"] == site
                and abs(float(stamp["rgb_original_ms"]) - float(stamp["depth_ms"]))
                <= 10
            ):
                A = np.eye(4)
                A[:3, 3] = a["xyz"]
                A[:3, :3] = np.array(r["rotation"]).T
                j = r["ref"]
                T = np.linalg.inv(P[j] @ E) @ A @ E
                ct, m, w = score(depth(n, r["i"]), depth(*keys[j]), T)
                row.update(N=ct, med=m, within=w, dist=np.linalg.norm(T[:3, 3]))
            rows.append(row)
    csvfile(file.with_suffix(".csv"), rows)


for_judgment = ["query_01", "stereo_query"]


def summary(file):
    import csv

    rows = list(csv.DictReader(file.open()))
    for lab, (s, n) in enumerate(zip(sites, for_judgment)):
        v = [r for r in rows if r["seq"] == n]
        if "loss" in file.name:
            print(
                file.stem,
                s,
                "blank",
                sum(bool(r["room"]) for r in v[180:210]),
                "recovery",
                next((r["i"] for r in v[210:] if r["room"] == s), None),
                "before",
                sum(bool(r["room"]) for r in v[165:180]),
            )
            continue
        for k, u in [("all", v)] + ([("step8", v[::8])] if len(v) > 301 else []):
            a = [r for r in u if r["room"]]
            b = [float(r["med"]) for r in a if int(r["N"]) >= 500]
            print(
                file.stem,
                s,
                k,
                len(u),
                "top",
                sum(int(r["top"]) == lab for r in u),
                "miss20",
                sum(int(r["lab2"]) == 20 * (1 - lab) for r in u),
                "noPose",
                sum(int(r["branches"]) == 0 for r in u),
                "ans",
                len(a),
                "wrong",
                sum(r["room"] != s for r in a),
                "first",
                next((r["i"] for r in a if r["room"] == s), None),
                "depth",
                len(b),
                round(float(np.median(b)) * 100, 2) if b else None,
                sum(m < 0.05 for m in b),
                sum(m > 0.15 for m in b),
                dict(Counter(r["source"] for r in a)),
            )


if __name__ == "__main__":
    from pathlib import Path

    for name in sys.argv[1:]:
        file = Path(name)
        if file.suffix == ".json":
            assess(file)
        summary(file.with_suffix(".csv"))
