"""Иерархия полостей и связных мест. Граф переходов хранит конкретную пару граничных ячеек."""

import sys

import numpy as np
from floorplan import HALF, STEP, load
from regions import RasterGraph, hierarchy
from room_data import bundle
from scipy import ndimage as nd
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def partition(mask):
    # Иерархия Topology использует 10 см. Границы и контакты уточняем на исходных 5 см.
    small = mask[::2, ::2]
    components, _n = nd.label(small)
    parent = np.full(mask.shape, -1, "i4")
    labels = parent.copy()
    offset = 0
    base = 0
    for i, box in enumerate(nd.find_objects(components), 1):
        m = components[box] == i
        if m.sum() < 4:
            continue
        lab, centers, parents, _groups, _, _ = hierarchy(m)
        a, b = np.where(m)
        aa = 2 * (a + box[0].start)
        bb = 2 * (b + box[1].start)
        labels[aa, bb] = lab[a, b] + offset
        parent[aa, bb] = parents[a, b] + base
        base += 1 + int(parents.max())
        offset += len(centers)
    if not offset:
        raise ValueError("Нет мест на карте")
    idx = nd.distance_transform_edt(
        labels < 0, return_distances=False, return_indices=True
    )
    for arr in (labels, parent):
        arr[mask] = arr[tuple(idx[:, mask])]
        arr[~mask] = -1
    # Узкие шейки могут исчезнуть при прореживании. Не объединяем несвязные адреса.
    from skimage.measure import label

    lab = label(labels, background=-1, connectivity=1) - 1
    return lab, parent


def graph(mode, site, correction=None):
    a = load(mode, site, correction)
    p = bundle(mode, site)
    allow = a["allowed"]
    labels, parents = partition(allow)
    dist = nd.distance_transform_edt(allow) * STEP
    centers = np.asarray(
        nd.maximum_position(dist, labels, np.arange(labels.max() + 1)), int
    )
    contacts = {}
    for axis in (0, 1):
        i, j = np.where(np.diff(labels, axis=axis) != 0)
        x, y = i + (axis == 0), j + (axis == 1)
        for u, v, h, k in zip(i, j, x, y, strict=True):
            left = labels[u, v]
            right = labels[h, k]
            if min(left, right) < 0:
                continue
            key = tuple(sorted((left, right)))
            margin = min(dist[u, v], dist[h, k])
            if key not in contacts or contacts[key][0] < margin:
                contacts[key] = (margin, u, v, h, k)
    edges = np.array(list(contacts), int).reshape(-1, 2)
    portals = np.array(list(contacts.values())).reshape(-1, 5)
    # Пример длинного проезда строится без сведений симулятора.
    g = road(allow)
    seed = g.snap(centers[dist[tuple(centers.T)].argmax()])

    def far(i):
        d = dijkstra(g.graph, indices=i)
        return int(np.where(np.isfinite(d), d, -1).argmax())

    begin = far(seed)
    path = g.path(begin, far(begin))
    ids = labels[tuple(np.asarray(path).T)]
    names = ids[np.r_[True, np.diff(ids) != 0]]
    out = {
        "centers": centers,
        "edges": edges,
        "portals": portals,
        "labels": labels,
        "parents": parents,
        "path": path,
        "names": names,
        "margin": dist.astype("f"),
        "signature": a["signature"],
        "edits": a["edits"],
    }
    if correction is None:
        np.savez_compressed(p / "places.npz", **out)
    print(mode, site, len(centers), len(edges), len(path), len(names), flush=True)
    return out


def road(mask):
    # Общий множитель стоимости 0.1 в RasterGraph не влияет на найденный путь.
    return RasterGraph(
        mask, 1 + (HALF / np.maximum(nd.distance_transform_edt(mask) * STEP, STEP)) ** 2
    )


def nearest(a, labels):
    pos = np.argwhere(labels >= 0)
    tree = cKDTree(pos * STEP + a["origin"])
    ids = labels[tuple(pos.T)]

    def query(xy):
        gap, i = tree.query(xy)
        return np.where(gap <= HALF, ids[i], -1)

    return query


if __name__ == "__main__":
    for name in sys.argv[1:]:
        graph(*name.split("/"))
