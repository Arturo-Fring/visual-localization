"""Контроль на непрямых связях между проходами с фиксированным списком пар."""

from base import E, csv, csvfile, np, out, read
from fuse import floor
from metrics import depth, score
from windows import root, sites


def run(site):
    p = root / site
    keys = read(out / site / "keys.json")
    graphs = [
        dict(np.load(f))
        for f in [out / site / "graph.npz", p / "dense.npz", p / "aug.npz"]
    ]
    g = graphs[-1]
    ids = np.flatnonzero(g["L"] == 0)
    B = floor([keys[k] for k in ids], g["X"][ids])
    np.save(p / "basis.npy", B)
    print(
        site, "heights", np.percentile((B @ g["X"][ids])[:, 2, 3], [0, 10, 50, 90, 100])
    )
    used = {tuple(sorted(ij)) for f in graphs for ij in f["pairs"]}
    eligible = np.all([f["L"] == 0 for f in graphs], axis=0)
    X = graphs[0]["X"]
    rows = []
    for i in np.flatnonzero(eligible):
        ds = np.linalg.norm(X[:, :3, 3] - X[i, :3, 3], axis=1)
        sim = X[:, :3, 2] @ X[i, :3, 2]
        for j in np.argsort(ds + 1 - sim):
            if (
                j <= i
                or keys[i][0] == keys[j][0]
                or not eligible[j]
                or (i, j) in used
                or not (0.12 < ds[j] < 1.25 and sim[j] > 0.75)
            ):
                continue
            row = {"i": i, "j": j}
            for label, f in zip(["pilot", "dense", "aug"], graphs):
                t = f["X"]
                n, m, w = score(
                    depth(*keys[j]), depth(*keys[i]), np.linalg.inv(t[i] @ E) @ t[j] @ E
                )
                row[label + "N"] = n
                row[label] = m
                row[label + "W"] = w
            rows.append(row)
            break
    csvfile(p / "indirect.csv", rows)
    for k in ["pilot", "dense", "aug"]:
        v = [
            r for r in rows if min(r[t + "N"] for t in ["pilot", "dense", "aug"]) >= 500
        ]
        print(
            site,
            k,
            len(rows),
            len(v),
            np.percentile([r[k] for r in v], [25, 50, 75, 90]),
            np.median([r[k + "W"] for r in v]),
            sum(r[k] < 0.05 for r in v),
            sum(r[k] < r["pilot"] for r in v),
        )


if __name__ == "__main__":
    for site in sites:
        run(site)
    d = {}
    for r in csv.DictReader((root / "windows.csv").open()):
        if int(r["count"]) >= 500:
            d.setdefault(r["method"], {})[r["name"], r["i"]] = float(r["med"])
    common = set.intersection(*(set(d[k]) for k in d if k != "sfm"))
    print(
        "common",
        len(common),
        {
            k: round(np.median([v[x] for x in common]) * 100, 2)
            for k, v in d.items()
            if k != "sfm"
        },
    )
