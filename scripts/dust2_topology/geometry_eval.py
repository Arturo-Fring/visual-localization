"""Независимый контроль площади, границ и маршрутов на конфигурационной решётке."""

import itertools
import json

import numpy as np
from frame import CELL, HALF, H, next_cells
from paths import route, routes
from regions import RasterGraph, component, hierarchy
from scipy import ndimage as nd
from sweep_check import checked_sweep
from terrain import maps


def borders(l, code):
    mask = l >= 0
    pairs = []
    for axis in (0, 1):
        next_l = next_cells(l, axis)
        pairs.append(mask & (next_l >= 0) & (l != next_l))
    boundary = pairs[0] | pairs[1]
    clear = nd.distance_transform_edt(code == 4) * CELL
    n = int(l.max() + 1)
    rng = np.random.default_rng(311)
    parts = []
    snippets = []
    for i in range(n):
        k = l == i
        parts.append(nd.label(k)[1])
        q = np.argwhere(k & (code == 4))
        if not len(q):
            continue
        a, b = q[rng.integers(len(q), size=(2, 200))]
        ij = np.rint(
            a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 80)[None, :, None]
        ).astype(int)
        snippets.extend((code[tuple(ij.transpose(2, 0, 1))] == 4).all(1))
    return {
        "count": n,
        "split": int(sum(x > 1 for x in parts)),
        "perimeter": float(sum(x.sum() for x in pairs) * CELL),
        "los": float(np.mean(snippets)),
        "gap": float(np.mean(clear[boundary])) if boundary.any() else None,
        "inside": float(np.mean(clear[mask & ~boundary])),
    }


def physical(x, code):
    l, n = nd.label(x)
    return {
        "n": int(x.sum()),
        "classes": np.bincount(code[x], minlength=5).tolist(),
        "precision": float(np.mean(code[x] == 4)),
        "recall": float(x[code == 4].mean()),
        "islands": int(n),
        "largest": int(np.bincount(l[x]).max()),
    }


def paths(code, z, alternatives):
    main = routes()
    graph, d, _, _ = main
    reps = np.array(graph["representatives"])
    rng = np.random.default_rng(98321)
    short = routes("short")[1]
    pairs = np.argwhere(np.triu(np.isfinite(short) & (short >= 5)))
    pairs = pairs[rng.permutation(len(pairs))[:200]]
    if not len(pairs):
        raise ValueError("Нет пар для проверки при минимальном расстоянии 5 м")
    worst = tuple(
        map(int, np.unravel_index(np.where(np.isfinite(d), d, -1).argmax(), d.shape))
    )
    (H / "route.json").write_text(json.dumps(route(*worst, main)))
    out = {}
    for name in ["short", "strict", "medium", "graph", *alternatives]:
        if name not in alternatives:
            data = routes(name)
        else:
            grid = RasterGraph(component(alternatives[name]))
            ids = grid.snap(reps)
        rows = []
        for a, b in pairs:
            if name not in alternatives:
                ij = np.array(route(int(a), int(b), data)["ij"])
            else:
                ij = grid.path(ids[a], ids[b])
                if max(np.linalg.norm(ij[[0, -1]] - reps[[a, b]], axis=1)) > 2:
                    continue
            bad = code[tuple(ij.T)] != 4
            rows.append([a, b, len(ij) - 1, bad.sum()])
        arr = np.array(rows).reshape(-1, 4)
        np.savetxt(
            H / "eval" / f"paths_{name}.csv",
            arr,
            delimiter=",",
            fmt="%d",
            header="from,to,steps,unsafe",
        )
        out[name] = {
            "total": len(pairs),
            "planned": len(rows),
            "valid": int(sum(r[3] == 0 for r in rows)),
            "mean": float(np.mean([r[2] for r in rows]) * CELL) if rows else None,
        }
    out["edge_valid"] = int(
        sum(
            (code[tuple(np.array(link["path"]).T)] == 4).all()
            for link in graph["links"]
        )
    )
    out["edges"] = len(graph["links"])
    sweep = checked_sweep(H)
    checked = []
    for a, b in pairs:
        parts = route(int(a), int(b), main)["parts"]
        checked.append(
            all(
                sweep[tuple(sorted(pair))] == "clear"
                for pair in itertools.pairwise(parts)
            )
        )
    out["valid_swept"] = sum(checked)
    out["edges_swept"] = sum(status == "clear" for status in sweep.values())
    return out


def run():
    code = np.load(H / "eval/physical.npz")["code"]
    z = np.load(H / "regions.npz")
    masks = maps()
    for r in [0.15, 0.22, 0.30, 0.40, 0.55, 0.70]:
        masks[f"tube{r}"] = z["dist"] <= r
    for hw in [0.326, 0.526, 0.626]:
        masks[f"contact{hw}"] = maps(hw)["contact"]
    masks["area"] = z["labels"] >= 0
    geo = {k: physical(x, code) for k, x in masks.items()}
    split = {k: borders(z[k], code) for k in ["labels", "parents", "geo", "euclid"]}
    sens = {}
    for t in [0.1, 0.2, 0.3, 0.4]:
        l, _, p, _, _, _ = hierarchy(masks["area"], limit=t)
        sens[t] = [int(p.max() + 1), int(l.max() + 1)]
    road = paths(
        code, z, {k: masks[k] for k in ["slice", "area", "tube0.3", "tube0.55"]}
    )
    from sight import roles

    morph = {}
    for radius in [4 * HALF, 6 * HALF, 8 * HALF]:
        pred = roles(masks["area"], z["centers"], radius)
        actual = roles(code == 4, z["centers"], radius)
        acc = np.mean([p[0] == t[0] for p, t in zip(pred, actual, strict=True)])
        morph[str(round(radius, 3))] = {
            "accuracy": float(acc),
            "pred": pred,
            "target": actual,
        }
    print(H, road, flush=True)
    (H / "eval/space.json").write_text(
        json.dumps(
            {
                "cells": geo,
                "split": split,
                "sensitivity": sens,
                "routes": road,
                "roles": morph,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
