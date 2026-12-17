"""Привязка RGB к сети. Только карта обследования и признаки текущего кадра."""

import json
import sys
import time

import cv2
import numpy as np
import torch
from features import OUT, local, read


def build(kind="sift", extractor=None):
    from learned import cached

    k = np.array(json.loads((OUT / "map.json").read_text())["K"])
    poses = json.loads((OUT / "survey.json").read_text())
    points = []
    for i, pose in enumerate(poses):
        path = OUT / "survey" / f"{i:04}.png"
        p, d = (extractor or (cached if kind == "xfeat" else read))(path)
        # Z от центра пикселя. Исключаем небо, дальний фон и разрывы глубины.
        z = np.load(path.with_suffix(".npy"))
        x, y = np.rint(p).astype(int).T
        depth = z[y, x]
        smooth = (cv2.dilate(z, None) - cv2.erode(z, None))[y, x] < 0.08 * depth
        keep = (depth > 0.25) & (depth < 15) & smooth
        ids = np.flatnonzero(keep)[:400]
        yaw, pitch = np.deg2rad([pose["yaw"], pose["pitch"]])
        c, s = np.cos(yaw), np.sin(yaw)
        a, b = np.cos(pitch), np.sin(pitch)
        r = np.array([[s, -c, 0], [-c * b, -s * b, -a], [a * c, a * s, -b]])
        xyz = (
            np.c_[p[ids], np.ones(len(ids))] @ np.linalg.inv(k).T * depth[ids, None]
        ) @ r + pose["center"]
        points.append((xyz.astype("f"), d[ids], np.full(len(ids), i, "i"), p[ids]))
    np.savez(
        OUT / (kind + "_landmarks.npz"),
        **dict(zip(["xyz", "d", "view", "uv"], map(np.concatenate, zip(*points)))),
    )


def solve(q, xyz, k):
    if len(q) < 6:
        return None
    ok, r, t, ids = cv2.solvePnPRansac(
        xyz,
        q,
        k,
        None,
        iterationsCount=1200,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_AP3P,
    )
    if not ok or len(ids) < 6:
        return None
    ids = ids.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ids], q[ids], k, None, r, t)
    R = cv2.Rodrigues(r)[0]
    cam = xyz @ R.T + t.T
    pix = cam @ k.T
    diff = np.linalg.norm(pix[:, :2] / np.maximum(pix[:, 2:], 1e-6) - q, axis=1)
    ids = np.flatnonzero((diff < 3) & (cam[:, 2] > 0.1))
    if len(ids) < 6:
        return None
    return -R.T @ t.ravel(), R, ids, float(np.median(diff[ids]))


class Locator:
    def __init__(self, layout="full", version="v2", noise=False, kind=None):
        self.version = version
        kind = self.kind = kind or ("xfeat" if version.startswith("x") else "sift")
        self.m = json.loads((OUT / "map.json").read_text())
        self.vertices = np.array(self.m["xyz"])
        self.label = np.array(self.m["labels"])
        self.stations = self.vertices[self.m["stations"]]
        self.node = self.label[self.m["stations"]]
        self.use = {
            "full": np.ones(864, bool),
            "wide": np.arange(864) % 2 == 0,
            "dense": np.arange(864) < 432,
        }[layout]
        with np.load(OUT / (kind + "_landmarks.npz")) as data:
            idx = self.use[data["view"]]
            if version not in ("v1", "x1"):
                idx &= data["xyz"][:, 2] > self.stations[data["view"] // 12, 2] + 0.35
            self.view = data["view"][idx]
            self.xyz = data["xyz"][idx]
            if noise:
                # На станцию одна общая ошибка регистрации, на точку отдельная ошибка Z.
                rng = np.random.default_rng(9541)
                shift = rng.normal(0, 0.03, (72, 3))
                angle = rng.normal(0, np.deg2rad(1), 72)
                origin = self.stations[self.view // 12] + [0, 0, 0.55]
                delta = (self.xyz - origin) * (
                    1 + rng.normal(0, 0.01, (len(self.xyz), 1))
                )
                cs, sn = np.cos(angle[self.view // 12]), np.sin(angle[self.view // 12])
                x, y = delta[:, :2].T.copy()
                delta[:, :2] = np.c_[cs * x - sn * y, sn * x + cs * y]
                self.xyz = (origin + shift[self.view // 12] + delta).astype("f")
            self.uv = data["uv"][idx]
            self.bank = torch.tensor(
                data["d"][idx], device="cuda", dtype=torch.float16
            ).T.contiguous()
        print(layout, len(self.view), "landmarks", flush=True, file=sys.stderr)

    def locate(self, rgb, k):
        from learned import learned

        return self.predict(*(learned if self.kind == "xfeat" else local)(rgb), k)

    def match(self, d, subset=None):
        # Два ближайших соседа во всей карте. Вычисление блоками ограничивает VRAM.
        if not len(d):
            return np.array([], int), np.array([])
        desc = torch.tensor(d, device="cuda", dtype=torch.float16)
        bank = (
            self.bank
            if subset is None
            else self.bank.index_select(1, torch.as_tensor(subset, device="cuda"))
        )
        parts = []
        for block in desc.split(256):
            score = block @ bank
            best, ix = score.max(1)
            score.scatter_(1, ix[:, None], -1.0)
            alt = score.amax(1)
            parts.append((ix, (1 - best.float()) / (1 - alt.float()).clamp(min=1e-5)))
        ix, ratio = [torch.cat(s).cpu().numpy() for s in zip(*parts)]
        return (ix if subset is None else subset[ix]), np.sqrt(ratio.clip(0, 1))

    def predict(self, p, d, k):
        start = time.perf_counter()
        ix, ratio = self.match(d)
        votes = np.bincount(
            self.view[ix], weights=np.maximum(0.95 - ratio, 0) ** 2, minlength=864
        )
        best = np.argsort(-np.where(self.use, votes, -1))[: self.use.sum()]
        rank = list(dict.fromkeys(self.node[best // 12].tolist()))[:3]
        out = {"vote": rank, "ref": int(best[0]), "node": -1, "n": 0}
        proposal = self.fit(p, k, ix, ratio)
        if self.version == "v3" and not self.supported(proposal):
            # Повторный поиск внутри локальных карт. Ранжируем только по RGB-голосам.
            out["retry"] = True
            candidates = []
            tried = []
            for view in best:
                if votes[view] <= 0 or len(tried) == 4:
                    break
                station = self.stations[view // 12]
                if any(np.linalg.norm(station - t) < 3 for t in tried):
                    continue
                tried.append(station)
                near = np.linalg.norm(self.stations - station, axis=1) < 4.5
                subset = np.flatnonzero(near[self.view // 12])
                if len(subset) < 2:
                    continue
                new = self.fit(p, k, *self.match(d, subset))
                if self.supported(new):
                    candidates.append(new)
            candidates.sort(key=lambda c: -c["n"])
            proposal = None
            if candidates:
                winner = candidates[0]
                conflict = any(
                    t["n"] > 0.75 * winner["n"]
                    and np.linalg.norm(np.subtract(t["center"], winner["center"])) > 1.0
                    for t in candidates[1:]
                )
                if not conflict:
                    proposal = winner
        if proposal:
            out.update(proposal)
        out["ms"] = 1e3 * (time.perf_counter() - start)
        return out

    @staticmethod
    def supported(proposal):
        return (
            proposal is not None
            and proposal["n"] >= 10
            and proposal["thickness"] > 0.03
        )

    def fit(self, p, k, ix, ratio, *, full_rotation=False):
        ids = np.argsort(ratio)[: max(35, int((ratio < 0.87).sum()))]
        # Одна 3D-опора не должна считаться несколько раз.
        ids = ids[np.unique(ix[ids], return_index=True)[1]]
        xyz = self.xyz[ix[ids]]
        q = p[ids]
        sol = solve(q, xyz, k)
        if sol is not None:
            center, r, inl, err = sol
            dist = np.linalg.norm(self.vertices[:, :2] - center[:2], axis=1)
            v = np.argmin(dist)
            plausible = (
                dist[v] < 1.0
                and 0.2 < center[2] - self.vertices[v, 2] < 0.95
                and r[1, 2] < -0.88
            )
            if plausible:
                cloud = xyz[inl].astype(float)
                thickness = np.linalg.svd(cloud - cloud.mean(0), compute_uv=False)[
                    -1
                ] / np.sqrt(len(cloud))
                return {
                    **({"rotation": r.tolist()} if full_rotation else {}),
                    "thickness": float(thickness),
                    "node": int(self.label[v]),
                    "center": center.tolist(),
                    "n": len(inl),
                    "yaw": float(np.degrees(np.arctan2(r[2, 1], r[2, 0]))),
                    "err": err,
                    "matches": np.c_[
                        q[inl], xyz[inl], self.view[ix[ids[inl]]], self.uv[ix[ids[inl]]]
                    ]
                    .round(5)
                    .tolist(),
                }
        return None


class PlaceLocator:
    """RootSIFT по высоким опорам. Слабое обоснование требует согласия с XFeat."""

    def __init__(self, layout="full", noise=False):
        self.main = Locator(layout, "v2", noise)
        self.check = Locator(layout, "x1", noise)

    def verify(self, first, second):
        if first["n"] == 0:
            return dict(first, decision="no_pose")
        if self.main.supported(first):
            return dict(first, decision="volume")
        other = second()
        if (
            other["n"]
            and np.linalg.norm(np.subtract(first["center"], other["center"])) < 0.35
        ):
            return dict(first, decision="agreement", ms=first["ms"] + other["ms"])
        return {
            "node": -1,
            "n": 0,
            "decision": "ambiguous",
            "vote": first["vote"],
            "ref": first["ref"],
            "ms": first["ms"] + other["ms"],
        }

    def locate(self, rgb, k):
        cv2.setRNGSeed(443)
        return self.verify(self.main.locate(rgb, k), lambda: self.check.locate(rgb, k))

    def replay(self, path, k):
        from learned import cached

        return self.verify(
            self.main.predict(*read(path), k),
            lambda: self.check.predict(*cached(path), k),
        )
