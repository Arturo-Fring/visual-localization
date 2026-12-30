"""После решения по RGB сравниваем D4 запроса с D4 выбранной опоры."""

from base import E, csv, csvfile, json, np, out, read
from metrics import depth, score

for site, n in [("lab1", "query_01"), ("lab2", "stereo_query")]:
    p = out / site
    keys = read(p / "keys.json")
    P = np.load(p / "basis.npy") @ np.load(p / "graph.npz")["X"]
    timing = list(csv.DictReader((out / n / "frames.csv").open()))
    rows = []
    for r in csv.DictReader((p / "query.csv").open()):
        if not r["anchor"]:
            continue
        j = int(r["anchor"])
        k = int(r["frame"])
        q = timing[k]
        if abs(float(q["depth_ms"]) - float(q["rgb_original_ms"])) > 10:
            continue
        A = np.eye(4)
        A[:3, :3] = np.array(json.loads(r["rot"])).T
        A[:3, 3] = json.loads(r["xyz"])
        ct, err, w = score(
            depth(n, k), depth(*keys[j]), np.linalg.inv(P[j] @ E) @ A @ E
        )
        rows.append({"frame": k, "anchor": j, "pixels": ct, "med": err, "within": w})
    csvfile(p / "independent.csv", rows)
    valid = [r for r in rows if r["pixels"] >= 500]
    print(
        site,
        "consensus sync / >=500 / med / within5 / med>10cm",
        len(rows),
        len(valid),
        np.median([r["med"] for r in valid]),
        np.median([r["within"] for r in valid]),
        [r["frame"] for r in valid if r["med"] > 0.1],
    )
for n in ["static_01", "static_06"]:
    z = np.stack([depth(n, i)[::5, ::5] for i in range(150)])
    z[(z <= 0) | (z > 65.534)] = np.nan
    z = z[:, np.isfinite(z).sum(0) >= 120]
    med = np.nanmedian(z, 0)
    mad = np.nanmedian(abs(z - med), 0) * 1.4826
    print(n, len(med), np.percentile(med, [10, 50, 90]), np.percentile(mad, [50, 90]))
