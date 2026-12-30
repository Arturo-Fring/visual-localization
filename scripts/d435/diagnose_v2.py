"""Диагностика неоднозначных переходов, наблюдаемости, ошибок и отказов."""

from base import csv, csvfile, np, out, read
from scipy import ndimage as nd
from scipy.sparse.csgraph import connected_components
from windows import root, sites


def rows(path):
    return list(csv.DictReader(path.open()))


def mapping(s):
    p = root / s
    g = dict(np.load(p / "aug.npz"))
    keys = read(out / s / "keys.json")
    orig = dict(np.load(out / s / "graph.npz"))
    pairs = g["pairs"]
    kinds = g["kinds"]
    for kind in ["loop", "rgb", "flow"]:
        a = np.zeros((len(keys), len(keys)), bool)
        ij = pairs[(kinds != kind) & g["mask"]]
        a[tuple(ij.T)] = 1
        print(
            s,
            "without",
            kind,
            np.bincount(connected_components(a, directed=False)[1]).max(),
        )
        if kind == "rgb":
            for ix in np.flatnonzero((kinds == kind) & g["mask"]):
                i, j = pairs[ix]
                a[tuple(pairs[g["mask"]].T)] = 1
                a[i, j] = 0
                print(
                    s,
                    keys[i][1],
                    keys[j][1],
                    "largest after removal",
                    np.bincount(connected_components(a, directed=False)[1]).max(),
                )
    R = rows(out / s / "edges.csv")
    a = [r for r in R if int(r["j"]) - int(r["i"]) == 1 and r["kind"] == "near"]
    for flag in [True, False]:
        b = [r for r in a if (orig["L"][int(r["i"])] == orig["L"][int(r["j"])]) == flag]
        print(
            s,
            "adjacent same component",
            flag,
            len(b),
            "matches depth good area",
            np.median(
                [[float(r[k]) for k in ["n", "both", "good", "area"]] for r in b], 0
            ),
        )
    o = dict(np.load(p / "observed.npz"))
    f = o["state"] == 1
    print(
        s,
        "free centers by footprint",
        [(k, int(nd.minimum_filter(f, size=k).sum())) for k in [3, 7, 11, 15, 19]],
    )
    print(
        "raw blocked, unknown, free at auto center",
        np.bincount(o["state"][o["auto_reason"] == 0], minlength=3),
    )
    for name in ["pilot", "aug"]:
        G = orig if name == "pilot" else g
        B = np.load((out / s if name == "pilot" else p) / "basis.npy")
        h = (B @ G["X"])[:, 2, 3]
        print(
            s,
            name,
            "height 10/50/90 by pass",
            [
                np.round(
                    np.percentile(
                        h[(G["L"] == 0) & (np.arange(len(keys)) // 300 == i)],
                        [10, 50, 90],
                    ),
                    2,
                )
                for i in [0, 1]
            ],
        )


def localization(site, n):
    base = [r for r in rows(root / "rp_all_full.csv") if r["seq"] == n]
    for key in ["rgb", "rgbd", "multi", "blend"]:
        current = [r for r in rows(root / f"{key}.csv") if r["seq"] == n]
        idx = [
            i
            for i, (r, t) in enumerate(zip(base, current, strict=True))
            if min(int(r["N"]), int(t["N"])) >= 500
        ]
        v = np.array([[float(b[k]["med"]) for k in idx] for b in [base, current]])
        print(
            site,
            key,
            len(idx),
            "paired",
            np.median(v, axis=1),
            "<5",
            (v < 0.05).sum(1),
            ">15",
            (v > 0.15).sum(1),
            "recovered",
            sum(v[0] > v[1]),
        )
        reg = dict(np.load(root / site / "observed.npz"))
        addresses = []
        for r in read(root / f"{key}.json"):
            a = r["answer"]
            if not a or r["seq"] != n or a["map"] != site:
                continue
            cell = np.rint((np.array(a["xyz"][:2]) - reg["origin"]) / 0.05).astype(int)
            label = (
                int(reg["regions"][tuple(cell)])
                if ((cell >= 0) & (cell < reg["regions"].shape)).all()
                else -1
            )
            addresses.append({"i": r["i"], "observation": label})
        csvfile(root / site / f"{key}_places.csv", addresses)
        print(
            site,
            "addresses",
            sum(a["observation"] >= 0 for a in addresses),
            len(addresses),
        )
    if site == "lab2":
        result = []
        for name in ["x_all_full", "rp_all_full", "rgb", "multi", "blend"]:
            a = [r for r in rows(root / f"{name}.csv") if r["seq"] == n]
            for i, j in [
                (0, 152),
                (152, 225),
                (225, 400),
                (400, 457),
                (457, 536),
                (536, 697),
                (697, 845),
            ]:
                v = a[i:j]
                result.append(
                    {
                        "name": name,
                        "start": i,
                        "end": j - 1,
                        "lab2top": sum(int(r["top"]) for r in v),
                        "matches": np.median([int(r["matches"]) for r in v]),
                        "noPose": sum(r["branches"] == "0" for r in v),
                        "accepted": sum(bool(r["room"]) for r in v),
                        "good": sum(
                            int(r["N"]) >= 500 and float(r["med"]) < 0.05 for r in v
                        ),
                    }
                )
        csvfile(root / "intervals.csv", result)


if __name__ == "__main__":
    for s, n in zip(sites, ["query_01", "stereo_query"]):
        mapping(s)
        if (root / "blend.csv").exists():
            localization(s, n)
