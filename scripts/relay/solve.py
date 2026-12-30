"""Локальные RGB-позы относительно камер и объединение опор на графе станций."""

import cv2
import numpy as np
from links import graph
from visual import ROOT, reference

# Номер столбца фиксирован для журналов и воспроизведения.
COLUMNS = [
    "station",
    "view",
    "kind",
    "px",
    "py",
    "pz",
    "yaw",
    "pitch",
    "n",
    "total",
    "err",
    "ratio",
    "spread",
    "support",
    "coverage",
    "sim",
    "order",
    "views",
    "strength",
    "light",
    "corr",
    "overlap",
    "age",
    "speed",
]
IDX = {k: i for i, k in enumerate(COLUMNS)}


def estimate(k, uv, xyz, ratio, view, rank, similarity, kind, stations, *, min_up=0.85):
    if len(uv) < 6:
        return
    q = np.ascontiguousarray(uv, "f")
    a = np.ascontiguousarray(xyz, "f")
    ok, r, t, ids = cv2.solvePnPRansac(
        a,
        q,
        k,
        None,
        iterationsCount=120,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_AP3P,
    )
    if not ok or len(ids) < 6:
        return
    inside = ids.ravel()
    r, t = cv2.solvePnPRefineLM(a[inside], q[inside], k, None, r, t)
    R = cv2.Rodrigues(r)[0]
    c = -R.T @ t.ravel()
    if not np.isfinite(c).all() or -R[1, 2] < min_up:
        return
    pc = a @ R.T + t.T
    pix = pc @ k.T
    err = np.linalg.norm(pix[:, :2] / pix[:, 2:].clip(0.01) - q, axis=1)
    ix = np.flatnonzero((err < 3) & (pc[:, 2] > 0.1))
    if len(ix) < 6:
        return
    points = q[ix]
    hull = cv2.convexHull(points)
    coverage = cv2.contourArea(hull) / (480 * 360)
    uniq = len(np.unique(stations[ix]))
    spread = np.linalg.svd(a[ix] - a[ix].mean(0), compute_uv=False) / np.sqrt(len(ix))
    value = [
        view // 6,
        view,
        kind,
        *c,
        np.arctan2(R[2, 1], R[2, 0]),
        np.arcsin(-R[2, 2]),
        len(ix),
        len(a),
        np.median(err[ix]),
        np.mean(ratio[ix]),
        spread[-1],
        spread[1],
        coverage,
        similarity,
        rank,
        uniq,
        np.sum((1 - ratio[ix]) ** 2),
        0,
        0,
        0,
        0,
        0,
    ]
    return np.array(value, float), R, ix


class Mapper:
    group = 6
    direct_only = False

    def __init__(self):
        self.vec, self.xyz, self.off, self.K = reference()
        self.graph = graph()
        with np.load(ROOT / "tiles.npz") as data:
            self.probes = data["p"].reshape(-1, 1200, 3)
            self.luma = data["l"].reshape(-1, 1200).astype("f")
        self.inside = np.linalg.norm(self.probes, axis=2) < 16

    def photo(self, image, row, R):
        # Проверяем пиксели вне набора дескрипторов. Проверка не требует Z запроса.
        j = int(row[1])
        pc = (self.probes[j] - row[3:6]) @ R.T
        p = pc @ self.K.T
        uv = np.rint(p[:, :2] / p[:, 2:].clip(0.05)).astype(int)
        x, y = uv.T
        ok = (
            self.inside[j]
            & (pc[:, 2] > 0.15)
            & (x >= 0)
            & (x < 480)
            & (y >= 0)
            & (y < 360)
        )
        if ok.sum() >= 8:
            a = self.luma[j, ok]
            b = image[y[ok], x[ok]].astype("f")
            diff = np.abs(a - b)
            a -= a.mean()
            b -= b.mean()
            row[19:22] = [
                np.median(diff),
                a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 0.1),
                ok.mean(),
            ]

    def solve(self, image, points, match, trace=False):
        views = match["view"]
        rat = match["ratio"].astype("f")
        good = rat < 0.86
        score = (((1 - rat) * good) ** 2).sum(1)
        order = np.argsort(-score)
        proposals = []
        details = []

        def attempt(seed, subset, kind):
            u, v = np.where(good[subset])
            if len(u) < 6:
                return
            sub = np.asarray(subset)[u]
            ix = match["query"][sub, v].astype(int)
            ratio = rat[sub, v]
            # В объединённом решении оставляем одно назначение для каждого пикселя.
            if kind:
                sort = np.argsort(ratio)
                keep = sort[np.unique(ix[sort], return_index=True)[1]]
                ix, ratio, sub, v = [a[keep] for a in (ix, ratio, sub, v)]
            rows = self.off[views[sub]] + match["ref"][sub, v]
            xyz = self.xyz[rows]
            base = views[seed] // self.group
            st = views[sub] // self.group
            if kind:
                for station in np.unique(st):
                    if station != base:
                        ids = station == st
                        xyz[ids] = self.graph[base][station](xyz[ids])
            result = estimate(
                self.K,
                points[ix],
                xyz,
                ratio,
                views[seed],
                seed,
                match["sim"][seed],
                kind,
                st,
            )
            if result is None:
                return
            row, R, inside = result
            row[0] = base
            self.photo(image, row, R)
            proposals.append(row)
            if trace:
                details.append((points[ix[inside]], xyz[inside], R, rows[inside]))

        for seed in order[: 12 if self.direct_only else 8]:
            attempt(seed, [seed], 0)
        seen = set()
        for seed in [] if self.direct_only else order:
            base = views[seed] // self.group
            if base in seen:
                continue
            subset = [j for j in order if views[j] // self.group in self.graph[base]]
            if len(subset) < 2:
                continue
            attempt(seed, subset, 1)
            seen.add(base)
            if len(seen) >= 4:
                break
        return np.array(proposals).reshape(-1, len(COLUMNS)), details
