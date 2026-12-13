"""Проверка конкурирующих поз только по RGB запроса и синтетической проекции карты."""

import json
import sys
import time

import cv2
import numpy as np
from decision import matrix, rank, records
from locator import solve
from paint import Renderer
from room_data import ROOT, grid_k
from sequence_graph import lk
from workspace import clips


def correlation(gray, rendered, z):
    # Фильтр низких частот удаляет общий сдвиг яркости. Сравнение на общей видимой области.
    use = cv2.erode((z > 0).astype("u1"), np.ones((7, 7), "u1")).astype(bool)

    def high(a):
        u = a.astype("f")
        return (u - cv2.GaussianBlur(u, (7, 7), 1.5))[use]

    x, y = high(gray), high(rendered)
    return float((x @ y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-6))


def probe(renderer, h, gray, kind, refine):
    c = np.array(h["c"])
    r = np.array(h["r"])
    rgb, z = renderer.render(c, r, kind)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    score = correlation(gray, img, z)
    if not refine:
        return score, None
    p = cv2.goodFeaturesToTrack(img, 500, 0.01, 5, mask=(z > 0).astype("u1"))
    if p is None:
        return score, None
    p = p.reshape(-1, 2)
    q, valid = lk(img, gray, p)
    valid &= (q < [240, 180]).all(1)
    p, q = p[valid], q[valid]
    if len(p) < 6:
        return score, None
    x, y = np.rint(p).astype(int).T
    k = grid_k(renderer.k, 240)
    xyz = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(k).T * z[y, x, None]) @ r + c
    cv2.setRNGSeed(443)
    fit = solve(q, xyz.astype("f"), k)
    if fit is None:
        return score, None
    pos, rot, inliers, _err = fit
    if len(inliers) < 10 or not np.isfinite(pos).all() or -rot[1, 2] < 0.85:
        return score, None
    return score, pos.tolist()


def run(mode, site):
    renderer = Renderer(mode, site)
    model = dict(np.load(ROOT / "weights.npz"))
    rows = []
    t = time.monotonic()
    ambiguous = 0
    for b, (clip, order) in enumerate(
        zip(records(mode, "test"), clips("test"), strict=True)
    ):
        for j, (frame, x, (tag, i)) in enumerate(
            zip(clip, matrix(clip), order, strict=True)
        ):
            nodes = frame["h"]
            score = rank(nodes, x, model, "full")
            indices = [k for k in np.argsort(-score) if nodes[k]["site"] == site]
            if not indices:
                continue
            lead = nodes[indices[0]]
            others = [
                k
                for k in indices[1:]
                if np.linalg.norm(np.subtract(nodes[k]["xy"], lead["xy"])) > 0.5
            ]
            # Весь набор реальных конфликтов внутри карты плюс равномерный срез потока.
            if not others and j % 10:
                continue
            gray = cv2.resize(
                cv2.imread(str(ROOT / "test" / tag / "rgb" / f"{i:05}.png"), 0),
                (240, 180),
                interpolation=cv2.INTER_AREA,
            )
            ids = [indices[0]] + others[:1]
            ambiguous += int(bool(others))
            result = []
            for idx in ids:
                h = nodes[idx]
                obs = {"xy": h["xy"], "score": float(score[idx]), "n": h["n"]}
                for kind in ("mesh", "texture", "gauss"):
                    begin = time.monotonic()
                    corr, refined = probe(renderer, h, gray, kind, idx == ids[0])
                    obs[kind] = [corr, refined, 1000 * (time.monotonic() - begin)]
                result.append(obs)
            rows.append([b, j, result])
    dest = ROOT / "probes" / mode
    dest.mkdir(exist_ok=True, parents=True)
    (dest / (site + ".json")).write_text(json.dumps(rows, allow_nan=False))
    print(mode, site, len(rows), ambiguous, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        run(*name.split("/"))
