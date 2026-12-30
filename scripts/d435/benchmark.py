"""Общий контроль относительных поз на парах с разрывом в четыре позиции."""

from base import E, csvfile, np, out, project, transform
from metrics import cloud, depth, score
from windows import root, windows


def scaled(name, method, ids, seq, site):
    if method in ("pilot", "dense", "aug"):
        path = (
            out / site / "graph.npz"
            if method == "pilot"
            else root / site / f"{method}.npz"
        )
        if not path.exists():
            return None
        with np.load(path) as a:
            P = a["X"][ids]
            P[a["L"][ids] != 0] = np.nan
        return P, 1.0
    path = root / f"{method}_{name}.npz"
    if not path.exists():
        return None
    a = dict(np.load(path))
    T = a["T"].astype(float)
    assert np.array_equal(a["ids"], ids)
    if "scale" in a:
        s = float(a["scale"])
    else:
        ratios = []
        for key, z in zip(seq, a["z"]):
            q = transform(E, cloud(depth(*key)))
            h, w = z.shape
            x, y = np.floor((project(q) + 0.5) * [w / 640, h / 480]).astype(int).T
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            ratios.extend(q[ok, 2] / np.maximum(0.001, z[y[ok], x[ok]]))
        s = float(np.median(ratios))
    T[:, :3, 3] *= s
    return T, s


def main():
    rows = []
    for method in ("pilot", "pix", "mapk", "vggt", "mast", "sfm", "dense", "aug"):
        for name, site, ids, seq in windows():
            res = scaled(name, method, ids, seq, site)
            if res is None:
                continue
            T, s = res
            for j in range(5):
                ct, err, w = 0, None, None
                if np.isfinite(T[[j, j + 4]]).all():
                    ct, err, w = score(
                        depth(*seq[j]),
                        depth(*seq[j + 4]),
                        np.linalg.inv(T[j + 4] @ E) @ T[j] @ E,
                    )
                rows.append(
                    {
                        "name": name,
                        "method": method,
                        "i": ids[j],
                        "j": ids[j + 4],
                        "scale": s,
                        "count": ct,
                        "med": err,
                        "within": w,
                    }
                )
        a = [r for r in rows if r["method"] == method]
        if a:
            v = [r for r in a if r["count"] >= 500]
            print(
                method,
                len(a),
                len(v),
                np.median([[r["med"], r["within"]] for r in v], 0),
                sum(r["med"] < 0.05 for r in v),
                [
                    round(np.median(z) * 100, 1) if z else "-"
                    for key, *_ in windows()
                    for z in [[r["med"] for r in v if r["name"] == key]]
                ],
            )
    csvfile(root / "windows.csv", rows)


if __name__ == "__main__":
    main()
