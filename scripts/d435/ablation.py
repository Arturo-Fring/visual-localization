"""Проверка вклада повторного отсева факторов без ICP."""

from base import E, csvfile, np, out, read
from diagnose_v2 import rows
from metrics import depth, score
from windows import root, sites

for s in sites:
    p = root / s
    keys = read(out / s / "keys.json")
    g = dict(np.load(p / "prune.npz"))
    P = g["X"] @ E
    result = []
    for r in rows(p / "indirect.csv"):
        i, j = int(r["i"]), int(r["j"])
        if (
            g["L"][i]
            or g["L"][j]
            or min(int(r[k + "N"]) for k in ["pilot", "dense", "aug"]) < 500
        ):
            continue
        n, m, w = score(depth(*keys[j]), depth(*keys[i]), np.linalg.inv(P[i]) @ P[j])
        if n >= 500:
            result.append({**r, "prune": m, "pruneN": n, "pruneW": w})
    csvfile(p / "prune.csv", result)
    print(
        s,
        len(result),
        {
            k: float(np.median([float(r[k]) for r in result]))
            for k in ["pilot", "prune", "dense", "aug"]
        },
    )
