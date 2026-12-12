"""Иерархия по смежности и критерию Уорда. Кластеры сжимаются только по общей границе."""

import json

import numpy as np
from field_data import H, Map, P
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering


def build():
    m = Map()
    z = np.load(H / "regions.npz")
    graph = json.loads((H / "graph.json").read_text())
    ids = z["labels"]
    region = ids >= 0
    owners = ids[region]
    n = int(owners.max() + 1)
    centers = np.array([m.xy[ids == i].mean(0) for i in range(n)])
    loc = m.xyz[m.anchor, :2]
    assigned = owners[cKDTree(m.xy[region]).query(loc)[1]]
    # Если внутри области нет камер, интерполируем только для описания крупного уровня.
    weights = np.exp(-0.5 * cdist(centers, loc, "sqeuclidean") / 0.852**2)
    has = assigned == np.arange(n)[:, None]
    weights = np.where(has.any(1)[:, None], has, weights)
    weights /= weights.sum(1, keepdims=True)
    semantics = np.load(P / "semantic.npz")["hist"]
    descriptors = np.load(H / "ref_salad.npy")
    semantic = weights @ semantics
    visual = weights @ descriptors
    visual /= np.linalg.norm(visual, axis=1, keepdims=True)
    tab = np.load(P / "features.npz")
    xy = tab["centers"][:, :2]
    field = np.load(P / "forecast2.npz")["full_trees"]
    order = cKDTree(xy).query(m.xy[region])[1]
    predict = np.array([field[order[owners == i]].mean(0) for i in range(n)])
    edges = np.array([e[:2] for e in graph["borders"]])
    conn = csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    conn = conn + conn.T
    features = {"g": centers, "s": np.sqrt(semantic), "v": visual, "p": predict}
    for key, v in features.items():
        scale = np.mean(np.sum((v[edges[:, 0]] - v[edges[:, 1]]) ** 2, axis=1))
        features[key] = v / np.sqrt(max(scale, 1e-10))
    result = {}
    for mode in ("g", "gs", "gv", "gp", "gsvp"):
        x = features["g"]
        if len(mode) > 1:
            x = np.column_stack(
                [x] + [features[k] / np.sqrt(len(mode) - 1) for k in mode[1:]]
            )
        result[mode] = AgglomerativeClustering(
            n_clusters=(n + 1) // 2, connectivity=conn, linkage="ward"
        ).fit_predict(x)
    np.savez(P / "groups.npz", **result)
    np.savez(
        P / "attributes.npz",
        xy=centers,
        semantic=semantic,
        visual=visual,
        predict=predict,
        edges=edges,
        assigned=assigned,
    )
    print(P, n, (n + 1) // 2, int(has.any(1).sum()))


if __name__ == "__main__":
    build()
