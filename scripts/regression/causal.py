"""Перенос вероятностного фильтра. Одинаковые входы для всех абляций."""

from pathlib import Path

import numpy as np
from decide import forward, pick, utility
from relations import pack
from scipy.special import expit
from score import label, write
from sequence import read
from sequence_score import targets
from transfer_score import world


def controls(name, prob, valid, g):
    rng = np.random.default_rng(42)
    shuffled = {k: v.copy() for k, v in g.items()}
    for i in range(len(prob)):
        idx = np.flatnonzero(valid[i])
        perm = rng.permutation(idx)
        for key in ["temporal", "past"]:
            shuffled[key][i, idx] = g[key][i, perm]
    for tag, graph, alpha, binary in [
        ("unary", g, 0, False),
        ("half", g, 0.5, False),
        ("filter", g, 0.9, False),
        ("binary", g, 0.9, True),
        ("shuffled", shuffled, 0.9, False),
        ("no_reset", g, 1.0, False),
    ]:
        post = forward(
            name, prob, valid, graph, persistence=alpha, uniform_links=binary
        )
        index, score = pick(utility(post), valid)
        yield tag, np.where(score >= 0, index, -1)


def report(out, tag, index, success, bad):
    accept = index >= 0
    idx = np.arange(len(index)), index
    ok = success[idx] & accept
    gross = bad[idx] & accept
    out[tag] = {"ok": ok.sum(), "gross": gross.sum(), "reject": (~accept).sum()}
    return ok, accept


def relay():
    name = "room-office-2hz"
    root = Path(".lab/relay")
    bank = np.load(root / "room_rooms.npz")
    h = np.load(root / ("seq_" + name + ".npz"))
    rows, valid = pack(h["h"], h["lengths"])
    g = dict(np.load(root / ("graph_" + name + ".npz")))
    prob = np.load(root / ("scores_" + name + "_both.npz"))["unary"].mean(0)
    # Контроль со всеми метрическими связями, в том числе за пределами графа совместной видимости.
    ids = rows[:, :, 0].astype(int)
    pts = rows[:, :, 3:6] + bank["cams"][ids]
    site = bank["site"][ids]
    complete = motion(pts, rows[:, :, 6], site, np.full(len(rows), 0.5))
    variants = list(controls(name, prob, valid, g))
    variants.append(("global", dict(controls(name, prob, valid, complete))["filter"]))
    for tag, mask in [
        ("single", valid & (rows[:, :, 2] == 0) & (rows[:, :, 22] == 0)),
        ("fusion", valid & (rows[:, :, 22] == 0)),
        ("direct", valid & (rows[:, :, 2] == 0)),
    ]:
        for key, index in controls(name, prob, mask, g):
            if key in ("unary", "filter"):
                variants.append((tag + "_" + key, index))
    H = world("office")[0]
    Q = targets("studio", read("studio"), read("office-bank"))[1][::4]
    xy = pts[:, :, :2] @ H[:2, :2].T + H[:2, 3]
    distance = np.linalg.norm(xy - Q[:, None, :2, 3], axis=2)
    distance[site != 0] = np.inf
    out = evaluate(variants, distance <= 0.5, distance > 2)
    for tag, mask in [
        ("single", valid & (rows[:, :, 2] == 0) & (rows[:, :, 22] == 0)),
        ("fusion", valid & (rows[:, :, 22] == 0)),
        ("direct", valid & (rows[:, :, 2] == 0)),
        ("all", valid),
    ]:
        out[tag + "_oracle"] = {
            "available": mask.any(1).sum(),
            "ok": ((distance <= 0.5) & mask).any(1).sum(),
        }
    return out


def motion(pts, yaw, site, dt):
    n, k = site.shape
    g = np.zeros((n, k, k, 8), "f")
    d = np.linalg.norm(pts[:, :, None] - np.roll(pts, 1, axis=0)[:, None], axis=-1)
    angle = yaw[:, :, None] - np.roll(yaw, 1, axis=0)[:, None]
    g[:, :, :, 0] = np.log1p(10 * d)
    g[:, :, :, 1] = np.log1p(10 * np.abs(np.arctan2(np.sin(angle), np.cos(angle))))
    g[:, :, :, 7] = dt[:, None, None]
    return {
        "past": g,
        "temporal": site[:, :, None] == np.roll(site, 1, axis=0)[:, None],
    }


def evaluate(variants, good, bad):
    out = {}
    for tag, index in variants:
        ok, accept = report(out, tag, index, good, bad)
        if tag == "unary":
            old, base = ok, accept
        else:
            out[tag].update(
                fixed=(ok & base & ~old).sum(),
                spoiled=(old & accept & ~ok).sum(),
                recovered=(ok & ~base).sum(),
                lost=(old & ~accept).sum(),
            )
    return out


def joint(name, data=None, meta=None, truth=None):
    if data is None:
        data = read(name)
        meta = read(data["site"] + "-bank")
    P = np.asarray(meta["P"])
    rows = data["rows"]
    valid = np.zeros((len(rows), 8), bool)
    pose = np.tile(np.eye(4), (len(rows), 8, 1, 1))
    site = np.full(valid.shape, -1, int)
    prob = np.zeros(valid.shape + (3,))
    for i, row in enumerate(rows):
        for j, h in enumerate(row["h"]):
            valid[i, j] = True
            pose[i, j] = P[h["j"]] @ h["T"]
            site[i, j] = meta["components"][h["j"]]
            p = expit(h["logit"])
            # Для двух классов порог 0,8 означает цену ошибки 4 успеха.
            prob[i, j] = [p, (1 - p) * 2 / 3, (1 - p) / 3]
    dt = np.broadcast_to(data["dt"], len(rows))
    g = motion(pose[:, :, :3, 3], np.zeros_like(site), site, dt)
    z = pose[:, :, :3, 2]
    g["past"][:, :, :, 1] = np.log1p(
        10 * np.arccos(np.clip(z @ np.roll(z, 1, axis=0).transpose(0, 2, 1), -1, 1))
    )
    variants = list(controls(name, prob, valid, g))
    T, Q = truth if truth is not None else targets(name, data, meta)
    good, bad = valid.copy(), valid.copy()
    for i, row in enumerate(rows):
        for j, h in enumerate(row["h"]):
            good[i, j], bad[i, j] = label(np.linalg.inv(Q[i]) @ T[h["j"]] @ h["T"])
    if name == "studio":
        pose = world("joint-office")[0] @ pose
        dist = np.linalg.norm(pose[:, :, :2, 3] - Q[:, None, :2, 3], axis=-1)
        out = evaluate(variants, (dist <= 0.5) & valid, (dist > 2) & valid)
        out["oracle"] = {
            "ok": ((dist <= 0.5) & valid).any(1).sum(),
            "available": valid.any(1).sum(),
        }
        for key, answers in [
            ("slow", [r["answers"]["slow"] for r in rows]),
            ("fallback", [h[0] for h in read("fallback-studio4")]),
        ]:
            W = world("joint-office")[0] @ P
            delta = np.array(
                [
                    np.linalg.norm((W[h["j"]] @ h["T"] - q)[:2, 3]) if h else np.inf
                    for q, h in zip(Q, answers, strict=True)
                ]
            )
            out[key] = {
                "ok": (delta <= 0.5).sum(),
                "gross": ((delta > 2) & np.isfinite(delta)).sum(),
                "reject": np.isinf(delta).sum(),
                "beyond": ((delta <= 0.5) & ~((dist <= 0.5) & valid).any(1)).sum(),
            }
        return out
    return evaluate(variants, good, bad)


if __name__ == "__main__":
    result = {
        "relay": relay(),
        **{
            s: joint(s)
            for s in (
                "new",
                "hold",
                "stairs01",
                "stairs04",
                "joined-stairs01",
                "joined-stairs04",
            )
        },
    }
    studio = read("studio")
    result["studio"] = joint(
        "studio", dict(studio, rows=studio["rows"][::4], dt=0.5), read("office-bank")
    )
    write("causal", result)
    for k, row in result.items():
        print(k, [(t, v["ok"], v.get("gross")) for t, v in row.items()])
