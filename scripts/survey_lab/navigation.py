"""Supply the existing ROOM floor estimator and Studio with measured survey data."""

import json

import cv2
import numpy as np
from bank import load
from catalog import paths
from floorplan import compute
from inputs import ROOT
from profiles import CELL, auto, build, config, inputs, read
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
from vision import lift, move

KEY = "survey"
DIR = ROOT / "apartment_0/full"


def surface(f, m, poses, stride=4):
    y, x = np.mgrid[0:360:stride, 0:480:stride]
    uv = np.c_[x.ravel(), y.ravel()]
    for idx, T in zip(m["ids"], poses):
        z = f.depth(idx)
        xyz = move(lift(uv, z, f.K), T).reshape(*x.shape, 3)
        normal = np.cross(np.gradient(xyz, axis=0), np.gradient(xyz, axis=1))
        normal /= np.linalg.norm(normal, axis=2, keepdims=True).clip(1e-6)
        good = (z[y, x] > 0.25) & (z[y, x] < 6)
        yield np.c_[xyz[good], normal[good], f.rgb(idx)[y[good], x[good], ::-1]].astype(
            "f"
        )


def tracks(refs, directory=DIR):
    offset = np.cumsum([0] + [len(r[2]) for r in refs])
    edges = []
    for edge in json.loads((directory / "links.json").read_text()):
        if not edge["matches"]:
            continue
        edges.extend(np.array(edge["matches"]) + offset[[edge["i"], edge["j"]]])
    graph = coo_matrix(
        (np.ones(len(edges)), np.array(edges).T), shape=(offset[-1],) * 2
    )
    return connected_components(graph, directed=False)[1]


def prepare(key=KEY, directory=DIR, stride=4):
    p, out, mode, site = paths(key)
    p.mkdir(exist_ok=True, parents=True)
    f, m, refs, _ = load(site, "submaps" if site == "office" else "full", "base")
    if directory != DIR:
        m = dict(np.load(directory / "map.npz"))
        m["poses"] = m["raw"]
    assert not np.max(m.get("component", 0))
    # Camera RDF, approximately horizontal mobile rig. Infer up from the survey.
    up = -np.median(m["poses"][:, :3, 1], axis=0)
    up /= np.linalg.norm(up)
    R = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[2, 3] = 0.55 - np.median((R @ m["poses"][:, :3, 3].T)[2])
    poses = T @ m["poses"]
    np.savez(
        p / "frame.npz",
        xyz=poses[:, :3, 3],
        ids=m["ids"],
        rot=poses[:, :3, :3],
        K=f.K,
        T=T,
    )
    np.savez(
        p / "bank.npz",
        ids=m["ids"],
        cams=poses[:, :3, 3],
        rot=poses[:, :3, :3],
        view=np.concatenate([np.full(len(r[2]), r[0]) for r in refs]),
        track=tracks(refs, directory),
        uv=np.vstack([r[2] for r in refs]),
        xyz=np.vstack([move(r[4], poses[r[0]]) for r in refs]),
    )
    cloud = np.vstack(list(surface(f, m, poses, stride)))
    np.savez(
        p / "surface.npz",
        v=cloud[:, :3],
        normal=cloud[:, 3:6],
        color=cloud[:, 6:].astype("u1"),
    )
    compute(mode, site)
    grid, data = inputs(key)
    # Two deterministic endpoints in the largest measured component.
    cfg = {"side": 0.45, "height": 0.52, "clearance": 0.075, "slope": 12, "step": 0.045}
    result = auto(grid, data, config(cfg))
    labels, _ = nd.label(result["reason"] == 0)
    ij = np.argwhere(labels == np.bincount(labels.ravel())[1:].argmax() + 1)
    ends = [ij[0], ij[-1]]
    build(key, cfg, ends=ends, name="base")
    _folder, meta, g = read(key, "base")
    print(meta["stats"], "cells", len(g["path"]))
    # The editor uses a top-down preview only. Compute from measured colors.
    size = np.array(grid["floor"].shape) * 4
    rgb = np.zeros((*size, 3), "u1")
    filtered = cloud[(cloud[:, 2] < 0.82) & (cloud[:, 2] > -0.5)]
    idx = np.rint((filtered[:, :2] - grid["origin"]) * 4 / CELL).astype(int)
    valid = np.flatnonzero(((idx >= 0) & (idx < size)).all(1))
    order = valid[np.argsort(filtered[valid, 2])]
    rgb[tuple(idx[order].T)] = filtered[order, 6:]
    img = rgb.transpose(1, 0, 2)[::-1, :, ::-1]
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
    img[img.max(2) == 0] = [42, 32, 23]
    assert cv2.imwrite(str(out / "surface.jpg"), img)


if __name__ == "__main__":
    prepare()
