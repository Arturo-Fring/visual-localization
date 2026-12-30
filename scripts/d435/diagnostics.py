"""Данные для сводки и иллюстраций. Порог слабой пары один для всех серий."""

import matplotlib
from audit import compare
from base import (
    E,
    csv,
    csvfile,
    cv,
    groups,
    lift,
    load,
    np,
    out,
    project,
    read,
    transform,
)

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from scipy import ndimage as nd


def rows(p):
    return list(csv.DictReader(p.open()))


def motion():
    orb = cv.ORB_create(1400, fastThreshold=12)

    def ft(n, i, channel):
        with load(n, i) as f:
            a = f[channel]
        k, d = orb.detectAndCompute(a, None)
        return np.float32([v.pt for v in k]), d

    print(
        "active/passive RGB, H inliers and shift",
        compare(
            ft("active_stereo", 37, "rgb_original"),
            ft("passive_stereo", 37, "rgb_original"),
        ),
    )
    for n in ["active_stereo", "passive_stereo"]:
        diff = []
        for i in [0, 18, 37, 56, 74]:
            a, x = ft(n, i, "ir_left")
            b, y = ft(n, i, "ir_right")
            for m, l in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(x, y, k=2):
                if m.distance < 0.7 * l.distance:
                    dx, dy = a[m.queryIdx] - b[m.trainIdx]
                    if 2 < dx < 100:
                        diff.append(abs(dy))
        print(n, len(diff), np.percentile(diff, [50, 90]))
    for n in ["survey_forward_1", "survey_reverse", "stereo_forward", "stereo_reverse"]:
        values = []
        for i in range(0, 900, 60):
            with load(n, i) as f:
                d = f["depth"] * 0.001
                rgb = f["rgb_original"]
                aligned = f["rgb"]
            y, x = np.mgrid[0:480:5, 0:640:5]
            ok = (d[y, x] > 0.16) & (d[y, x] < 4)
            x, y = x[ok], y[ok]
            pts = lift(np.stack([x, y], 1), d[y, x])
            errs = []
            for T in (E, np.linalg.inv(E), np.eye(4)):
                uv = project(transform(T, pts))
                u, v = np.rint(uv).astype(int).T
                sel = (
                    (u > 1)
                    & (u < 638)
                    & (v > 1)
                    & (v < 478)
                    & (aligned[y, x].max(1) > 0)
                )
                errs.append(
                    np.mean(
                        abs(aligned[y[sel], x[sel]].astype(float) - rgb[v[sel], u[sel]])
                    )
                )
            values.append(errs)
        print(n, "projection MAE, E, inverse, I", np.median(values, axis=0))


def summary():
    inv = read(out / "inventory.json")
    print("N", len(inv), sum(a["good"] for a in inv), sum(a["files"] for a in inv))
    print("empty", [a["name"] for a in inv if not a["good"]])
    table = []
    seen = {}
    for a in inv:
        if not a["good"]:
            continue
        n = a["name"]
        f = rows(out / n / "frames.csv")
        for r in f:
            h = r["rgb_original_hash"]
            if h in seen and seen[h] != n:
                print("duplicate", n, seen[h])
            seen[h] = n
        dt = np.diff([float(r["depth_ms"]) for r in f])
        m = np.argmax(dt) + 1
        row = [
            n,
            a["good"],
            round(a["seconds"], 2),
            round(a["rate"], 2),
            a["depth"]["drops"],
            a["rgb_original"]["drops"],
            a["depth"]["duplicates"],
            a["rgb_original"]["duplicates"],
            round(a["rgb_original"]["max_skew"], 2),
            round(dt.max()),
            m,
            round(100 * a["valid"][1], 1),
            round(100 * a["usable"][1], 1),
            "/".join(f"{x:.2f}" for x in a["depth_m"]),
            round(a["lap"][1]),
            round(a["gray"][1]),
            round(a["dark"][2] * 100, 1),
            round(a["bright"][2] * 100, 1),
            round(a["keypoints"][1]),
            a["adj_weak"],
            str(a["far20"]) + "/" + str(a["far"]),
        ]
        print(*row)
        table.append(
            dict(
                zip(
                    [
                        "name",
                        "n",
                        "seconds",
                        "fps",
                        "missing_d",
                        "missing_rgb",
                        "dup_d",
                        "dup_rgb",
                        "skew_max",
                        "dt_max",
                        "dt_frame",
                        "valid",
                        "usable",
                        "z",
                        "lap",
                        "gray",
                        "dark90",
                        "white90",
                        "kp",
                        "weak",
                        "far",
                    ],
                    row,
                )
            )
        )
    csvfile(out / "summary.csv", table)
    for site, n in [("lab1", "query_01"), ("lab2", "stereo_query")]:
        p = out / site
        keys = read(p / "keys.json")
        g = dict(np.load(p / "graph.npz"))
        s = dict(np.load(p / "studio.npz"))
        lab, _nc = nd.label(s["reason"] == 0)
        print(
            site,
            "components",
            np.bincount(lab.ravel())[1:] * 0.0025,
            "labels",
            np.bincount((1 + s["labels"]).ravel())[1:] * 0.0025,
        )
        a = rows(p / "edges.csv")
        for kind in ["near", "far", "cross"]:
            z = [r for r in a if r["kind"] == kind]
            print(
                kind,
                len(z),
                sum(r["ok"] == "True" for r in z),
                [
                    sum(int(r[col]) >= 12 for r in z)
                    for col in ["sift_good", "xfeat_good", "pnp"]
                ],
            )
        q = rows(p / "query.csv")
        print(
            "query no consensus",
            [
                (t[0], t[-1])
                for y, sub in itertools.groupby(
                    q, key=lambda r: int(r["consensus"]) == 0
                )
                if y and len(t := [int(r["frame"]) for r in sub]) >= 3
            ],
        )
        for method in ["tree", "graph", "ba"]:
            print(
                method,
                sum(
                    r["method"] == method and int(r["pixels"]) > 100
                    for r in rows(p / "cross.csv")
                ),
            )
        fig, axs = plt.subplots(
            3, 2, figsize=(13, 6), layout="constrained", sharex=True
        )
        for col, name in enumerate(groups[site]):
            z = rows(out / name / "frames.csv")
            weak = np.array([float(r["adj"]) < 12 for r in z])
            weak[0] = False
            lap = np.array([float(r["lap"]) for r in z])
            print(name, "lap weak/strong", np.median(lap[weak]), np.median(lap[~weak]))
            axs[0, col].set_title(name)
            for ax, k, label in zip(
                axs[:, col],
                ["usable", "lap", "adj"],
                ["D4 0,25–4 м, доля", "Лапласиан, дисперсия", "Инлайеры H"],
            ):
                values = np.array([float(r[k]) for r in z])
                ax.plot(values, color="#147c80", lw=0.8)
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
                if k == "lap":
                    ax.set_yscale("log")
                if k == "adj":
                    ax.scatter(np.where(weak)[0], values[weak], s=5, color="#cc5b28")
                    ax.set_xlabel("Кадр")
                for j, key in enumerate(keys):
                    if key[0] == name and g["L"][j] != 0:
                        ax.axvspan(
                            key[1] - 1, key[1] + 2, color="#d95555", alpha=0.16, lw=0
                        )
        fig.savefig(p / "quality.png", dpi=140)


def stereo_plot():
    fig, axs = plt.subplots(2, 5, figsize=(15, 5.6), layout="constrained")
    for j, n in enumerate(["active_stereo", "passive_stereo"]):
        with load(n, 37) as f:
            l = f["ir_left"]
        a = dict(np.load(out / n / "pair37.npz"))
        d = a["D4"]
        lr = a["lr"]
        for ax, img, name in zip(
            axs[j],
            [l, d, lr, a["ffs"], np.where((d > 0) & (lr > 0), abs(d - lr), 0)],
            ["ИК L", "D4", "ROOM LR", "C-FFS", "|LR − D4|"],
        ):
            cm = plt.get_cmap(
                "gray"
                if name == "ИК L"
                else "magma"
                if name.startswith("|")
                else "turbo"
            ).copy()
            cm.set_bad("black")
            pic = ax.imshow(
                np.ma.masked_equal(img, 0),
                cmap=cm,
                vmin=0,
                vmax=255 if name == "ИК L" else 0.2 if name.startswith("|") else 4,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_title(name)
            if name.startswith("|") or name == "C-FFS":
                fig.colorbar(pic, ax=ax, shrink=0.72, label="м")
        axs[j, 0].set_ylabel("ИК включён" if j == 0 else "ИК выключен")
    fig.savefig(out / "stereo.png", dpi=140)


if __name__ == "__main__":
    motion()
    summary()
    stereo_plot()
