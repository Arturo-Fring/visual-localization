"""Пересчёт проходимости по поверхности ROOM. Нет доступа к геометрии симулятора."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from catalog import BUILDS, paths
from floorplan import override
from places import partition
from regions import RasterGraph
from robot_profiles import CELL, profile
from scipy import ndimage as nd
from scipy.spatial import cKDTree

DEFAULT = profile("room")
PARAMS = {
    "side": ("Сторона квадрата, м", DEFAULT["side"], 0.1, 3, 0.001),
    "gap": ("Боковой запас, м", DEFAULT["gap"], 0, 0.8, 0.005),
    "height": ("Верх габарита, м", DEFAULT["height"], 0.1, 2.5, 0.005),
    "clearance": ("Клиренс, м", DEFAULT["clearance"], 0, 0.4, 0.001),
    "slope": ("Уклон, °", DEFAULT["slope"], 0, 45, 0.1),
    "step": ("Неровность опоры, м", DEFAULT["step"], 0, 0.5, 0.001),
    "fill": ("До замера пола, м", DEFAULT["fill"], 0, 0.5, 0.01),
    "reach": ("До камеры, м", DEFAULT["reach"], 0.1, 10, 0.1),
}


def config(values):
    if set(values) - DEFAULT.keys():
        raise ValueError("Неизвестный параметр")
    c = {**DEFAULT, **values}
    for k, x in c.items():
        name, _, a, b, _ = PARAMS[k]
        if type(x) not in (int, float) or not a <= x <= b:
            raise ValueError(name)
    if c["clearance"] >= c["height"]:
        raise ValueError("Клиренс должен быть меньше высоты")
    return c


def configured(name, variant="base", **changes):
    """Новые исследования выбирают модель явно. config сохраняет API редактора."""
    values = profile(name, variant)
    if set(values) != set(PARAMS):
        raise ValueError(name)
    return config({**values, **changes})


def profile_for(key):
    # Режимы новых карт объявляются явно. Пропущенный режим вызывает KeyError.
    return {
        "sensor": "room",
        "stereo": "room",
        "sfm": "room",
        "dust": "room",
        "survey": "joint",
        "joint": "joint",
    }[BUILDS[key][0]]


def revisions(key):
    if key == "survey":
        return ("base",)
    return ("base", "wide" if profile_for(key) == "joint" else "small")


def inputs(key):
    p, out, _, _ = paths(key)
    out.mkdir(exist_ok=True, parents=True)
    a = dict(np.load(p / "auto.npz"))
    file = out / "support.npz"
    if file.exists():
        data = dict(np.load(file))
        if data["signature"] == a["signature"]:
            return a, data
    f = np.load(p / "frame.npz")
    mesh = np.load(p / "surface.npz")
    v = mesh["v"]
    ij = np.rint((v[:, :2] - a["origin"]) / CELL).astype(int)
    shape = a["reason"].shape
    ok = (ij >= 0).all(1) & (ij < shape).all(1)
    i, j = ij[ok].T
    grid = np.indices(shape).transpose(1, 2, 0) * CELL + a["origin"]
    gap = cKDTree(f["xyz"][:, :2]).query(grid)[0]
    dist = nd.distance_transform_edt(~np.isfinite(a["raw"])) * CELL
    z = v[ok, 2]
    data = {
        "signature": a["signature"],
        "i": i.astype("i4"),
        "j": j.astype("i4"),
        "z": z,
        "rel": z - a["floor"][i, j],
        "dist": dist,
        "gap": gap,
    }
    np.savez(file, **data)
    return a, data


def auto(a, data, c):
    floor = a["floor"]
    half = c["side"] / 2 + c["gap"]
    k = int(np.ceil(half / CELL - 1e-10))
    sample = [(x, y) for x in (-k, 0, k) for y in (-k, 0, k)]
    z = np.stack([np.roll(floor, (-x, -y), axis=(0, 1)) for x, y in sample]).reshape(
        9, -1
    )
    design = np.c_[np.array(sample) * CELL, np.ones(9)]
    plane = np.linalg.pinv(design) @ z
    slope = np.rad2deg(np.arctan(np.linalg.norm(plane[:2], axis=0))).reshape(
        floor.shape
    )
    residual = np.abs(design @ plane - z).max(0).reshape(floor.shape)
    known = (data["dist"] <= c["fill"]) & (data["gap"] < c["reach"])
    obs = np.zeros(floor.shape, bool)
    valid = (data["rel"] > c["clearance"]) & (data["rel"] < c["height"])
    obs[data["i"][valid], data["j"][valid]] = True
    reason = np.zeros(floor.shape, "u1")
    reason[residual > c["step"]] = 3
    reason[slope > c["slope"]] = 2
    reason[~nd.minimum_filter(known, 2 * k + 1, mode="constant", cval=0)] = 1
    return {
        "reason": clearance_map(reason, obs, k),
        "support_reason": reason,
        "slope": slope.astype("f"),
        "residual": residual.astype("f"),
        "known": known,
        "obstacle": obs,
        "k": k,
    }


def clearance_map(support, obs, k):
    reason = support.copy()
    reason[nd.maximum_filter(obs, 2 * k + 1)] = 5
    reason[obs] = 4
    return reason


def split(mask):
    if not mask.any():
        return np.full(mask.shape, -1, "i4"), np.full(mask.shape, -1, "i4")
    try:
        labels, parents = partition(mask)
    except ValueError as exc:
        if "Нет мест" not in str(exc):
            raise
        labels = nd.label(mask)[0] - 1
        parents = labels.copy()
    # Нельзя переносить родительскую метку через разрыв или шейку в одну клетку.
    from skimage.measure import label

    parents = label(parents, background=-1, connectivity=1) - 1
    return labels, parents


def topology(mask, ends, half):
    labels, parents = split(mask)
    margin = nd.distance_transform_edt(mask) * CELL
    centers = (
        np.asarray(
            nd.maximum_position(margin, labels, np.arange(labels.max() + 1)), int
        ).reshape(-1, 2)
        if mask.any()
        else np.empty((0, 2), int)
    )
    portals = {}
    for axis in (0, 1):
        a, b = np.where(np.diff(labels, axis=axis) != 0)
        x, y = a + (axis == 0), b + (axis == 1)
        for i, j, u, v in zip(a, b, x, y, strict=True):
            left, right = labels[i, j], labels[u, v]
            if min(left, right) < 0:
                continue
            key = tuple(sorted((left, right)))
            weight = min(margin[i, j], margin[u, v])
            if key not in portals or portals[key][0] < weight:
                portals[key] = (weight, i, j, u, v)
    edges = np.array(list(portals), int).reshape(-1, 2)
    contacts = np.array(list(portals.values())).reshape(-1, 5)
    comp, n = nd.label(mask)
    path = np.empty((0, 2), int)
    if not mask[tuple(ends.T)].all():
        status = "Конец пути вне допуска"
    elif len(set(comp[tuple(ends.T)])) > 1:
        status = "Нет связного пути"
    else:
        road = RasterGraph(mask, 1 + (half / np.maximum(margin, CELL)) ** 2)
        u, v = road.index[tuple(ends.T)]
        path = road.path(u, v)
        status = "Путь найден"
    chain = labels[tuple(path.T)]
    if len(chain):
        chain = chain[np.r_[True, np.diff(chain) != 0]]
    return {
        "labels": labels,
        "parents": parents,
        "centers": centers,
        "margin": margin.astype("f"),
        "edges": edges,
        "portals": contacts,
        "path": path,
        "names": chain,
        "parts": n,
        "status": status,
    }


def read(key, name):
    if key not in BUILDS or not re.fullmatch("[a-z0-9_-]{1,48}", name):
        raise ValueError("Имя версии")
    folder = paths(key)[1] / "profiles" / name
    spec = json.loads((folder / "config.json").read_text())
    with np.load(paths(key)[0] / "auto.npz") as auto:
        if spec["signature"] != str(auto["signature"]) or spec["key"] != key:
            raise ValueError("Версия создана на другой сборке ROOM")
    return folder, spec, dict(np.load(folder / "map.npz"))


def build(key, values=None, polygons=None, ends=None, *, name=None):
    if key not in BUILDS:
        raise ValueError("Неизвестная сцена")
    p, out, _, _ = paths(key)
    c = configured(profile_for(key), **(values or {}))
    a, data = inputs(key)
    if ends is None:
        ends = np.load(p / "places.npz")["path"][[0, -1]]
    ends = np.array(ends, float)
    if (
        ends.shape != (2, 2)
        or not np.isfinite(ends).all()
        or not (ends == np.rint(ends)).all()
        or (ends < 0).any()
        or (ends >= a["reason"].shape).any()
    ):
        raise ValueError("Проверьте координаты начала и конца")
    ends = ends.astype(int)
    patch = {"version": 1, "signature": str(a["signature"]), "polygons": polygons or []}
    centers, obstacles = [], []
    for poly in patch["polygons"]:
        pts = np.asarray(poly["cells"])
        action = poly["action"]
        obstacle = action in ("add", "remove")
        single = obstacle and pts.shape == (1, 2)
        if (
            action not in ("block", "pass", "add", "remove")
            or not np.issubdtype(pts.dtype, np.integer)
            or pts.ndim != 2
            or pts.shape[1] != 2
            or (
                not single and (len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2)
            )
        ):
            raise ValueError("Нужны три вершины контура с ненулевой площадью")
        if obstacle:
            obstacles.append(
                {
                    "action": "block" if action == "add" else "pass",
                    # Для одной клетки fillPoly получает три совпадающие вершины.
                    "cells": np.repeat(pts, 3, axis=0) if single else pts,
                }
            )
        else:
            centers.append(poly)
    edits = override(a, {**patch, "polygons": centers})
    delta = override(a, {**patch, "polygons": obstacles})
    spec = {
        "key": key,
        "signature": patch["signature"],
        "parameters": c,
        "ends": ends.tolist(),
        "version": 1,
    }
    digest = hashlib.sha256(
        json.dumps([spec, patch], sort_keys=True).encode()
    ).hexdigest()[:12]
    name = name or digest
    folder = out / "profiles" / name
    if (folder / "config.json").exists():
        old = json.loads((folder / "config.json").read_text())
        if old["hash"] != digest:
            raise ValueError("Версия уже существует с другими параметрами")
        return name
    result = auto(a, data, c)
    effective = {}
    reason = result["reason"]
    if obstacles:
        obs = (result["obstacle"] | (delta == -1)) & (delta != 1)
        reason = clearance_map(result["support_reason"], obs, result["k"])
        effective = {"obstacle": obs, "obstacle_edits": delta, "reason": reason}
    mask = ((reason == 0) | (edits == 1)) & (edits != -1)
    topo = topology(mask, ends, c["side"] / 2 + c["gap"])
    stats = {
        "area": round(float(mask.sum()) * CELL**2, 3),
        "parts": int(topo["parts"]),
        "places": len(topo["centers"]),
        "parents": int(topo["parents"].max() + 1),
        "edges": len(topo["edges"]),
        "length": round((len(topo["path"]) - 1) * CELL, 2)
        if len(topo["path"])
        else None,
        "status": topo["status"],
        "radius": round(result["k"] * CELL, 3),
        "cells": int(mask.sum()),
    }
    spec.update(hash=digest, stats=stats)
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "automatic.npz", **result)
    (folder / "edits.json").write_text(json.dumps(patch, indent=2) + "\n")
    np.savez_compressed(folder / "map.npz", **topo, **effective, mask=mask, edits=edits)
    (folder / "config.json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    )
    print(key, name, stats, flush=True)
    return name


def restore(data):
    """Импорт выгрузки редактора. Подпись защищает от смешения систем координат."""
    key = data["key"]
    if data["signature"] != str(np.load(paths(key)[0] / "auto.npz")["signature"]):
        raise ValueError("Другая сборка карты")
    return build(key, data["parameters"], data["polygons"], data["ends"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--restore"]:
        print(restore(json.loads(Path(sys.argv[2]).read_text())))
        sys.exit(0)
    for key in sys.argv[1:]:
        # Здесь концы задаёт ROOM. У Survey их выбирает navigation.prepare.
        if profile_for(key) != "room":
            raise ValueError("Для этой сборки используйте подготовку Survey Lab")
        for version in revisions(key):
            build(key, configured(profile_for(key), version), name=version)
