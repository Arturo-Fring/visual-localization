"""Пары с общим покрытием для сравнения и кадры с разрывами."""

import itertools

from audit import compare
from base import csv, cv, groups, load, np, out, panel, read


def read_rows(p):
    return list(csv.DictReader(p.open()))


for n, ids in [
    ("survey_forward_1", [9, 510, 550, 555, 560, 795]),
    ("survey_reverse", [15, 31, 64, 96, 129, 290]),
    ("stereo_forward", [393, 403, 412, 421, 432, 435]),
    ("stereo_reverse", [700, 720, 735, 740, 746, 761]),
    ("query_01", [0, 80, 112, 376, 401, 424]),
    ("stereo_query", [175, 200, 356, 425, 570, 688]),
]:
    images = []
    for i in ids:
        with load(n, i) as f:
            images.append(panel(f["rgb_original"][:, :, ::-1], i))
    if n == "survey_forward_1":
        pages = []
    pages.append(np.hstack(images))
cv.imwrite(str(out / "gaps.jpg"), np.vstack(pages))
for site in groups:
    p = out / site
    if site.startswith("lab"):
        g = dict(np.load(p / "graph.npz"))
        keys = read(p / "keys.json")
        rows = read_rows(p / "cross.csv")
        valid = [
            v
            for _, r in itertools.groupby(rows, key=lambda a: a["i"] + "-" + a["j"])
            for v in [list(r)]
            if min(int(a["pixels"]) for a in v) > 100
        ]
        for k in range(3):
            print(
                site,
                len(valid),
                valid[0][k]["method"],
                np.median(
                    [[float(v[k][a]) for a in ("med", "within")] for v in valid], 0
                ),
            )
        P = np.load(p / "basis.npy") @ g["X"]
        for n in groups[site]:
            h = np.array(
                [i for i in range(len(P)) if keys[i][0] == n and g["L"][i] == 0]
            )
            angles = np.degrees(np.arcsin(P[h, 2, 2]))
            print(n, "count", len(h), "pitch", np.percentile(angles, [10, 50, 90]))
            idx = h[:-1][np.diff(h) == 1]
            dt = np.array([(keys[k + 1][1] - keys[k][1]) / 15 for k in idx])
            print(
                "speed / omega",
                np.percentile(
                    np.linalg.norm(P[idx + 1, :3, 3] - P[idx, :3, 3], axis=1) / dt,
                    [50, 90],
                ),
                np.percentile(
                    np.rad2deg(
                        np.arccos(
                            np.clip(
                                (
                                    np.trace(
                                        P[idx, :3, :3].transpose(0, 2, 1)
                                        @ P[idx + 1, :3, :3],
                                        axis1=1,
                                        axis2=2,
                                    )
                                    - 1
                                )
                                / 2,
                                -1,
                                1,
                            )
                        )
                    )
                    / dt,
                    [50, 90],
                ),
            )
    for method in ["scaled", "raw"]:
        data = [
            r
            for r in read_rows(p / "pix.csv")
            if r["method"] == method and int(r["pixels"]) > 100
        ]
        print(site, method, len(data))
for n in ("active_stereo", "passive_stereo"):

    def feat(i, n=n):
        with load(n, i) as f:
            im = f["rgb_original"]
        k, d = cv.ORB_create(1400, fastThreshold=12).detectAndCompute(im, None)
        return np.float32([z.pt for z in k]), d

    print(n, "shift 0-74", compare(feat(0), feat(74)))
