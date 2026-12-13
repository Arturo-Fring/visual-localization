"""Иерархия полостей, мест и проходов на поле допустимых центров."""

import json

import gudhi
import numpy as np
from frame import CELL, HALF, H, Map, next_cells
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.segmentation import watershed
from terrain import maps


def component(mask):
    l, n = nd.label(mask)
    if n == 0:
        raise ValueError("Нет связной области")
    return l == np.argmax(np.bincount(l[mask]))


def distance(m, clean=False, stride=8):
    # Отметаем пропуски и длинные скачки. Истинная скорость не используется.
    c = m.xyz[:, :2]
    dx = np.diff(c, axis=0)
    step = np.linalg.norm(dx, axis=1)
    j = np.flatnonzero((np.diff(m.ids) == stride) & (step <= 1.6 * np.median(step)))
    if clean:
        j = j[m.anchor[j] & m.anchor[j + 1]]
    samples = c[j, None] + dx[j, None] * np.linspace(0, 1, 24)[None, :, None]
    return cKDTree(samples.reshape(-1, 2)).query(m.xy)[0]


class RasterGraph:
    def __init__(self, mask, weight=None, *, phases=None):
        if mask.ndim != 2 or not mask.any():
            raise ValueError("Для построения графа нужна непустая двумерная область")
        self.ij = np.argwhere(mask)
        self.index = np.full(mask.shape, -1, int)
        self.index[mask] = np.arange(len(self.ij))
        self.tree = cKDTree(self.ij)
        a, b = [], []
        for axis in (0, 1):
            v = next_cells(self.index, axis)
            ok = mask & (v >= 0)
            a.extend(self.index[ok])
            b.extend(v[ok])
        self.a = np.array(a, dtype=int)
        self.b = np.array(b, dtype=int)
        w = np.ones(len(self.a)) * CELL
        if weight is not None:
            w *= (weight[mask][self.a] + weight[mask][self.b]) / 2
        g = csr_matrix((w, (self.a, self.b)), shape=(mask.sum(),) * 2)
        self.graph = g + g.T
        if phases is not None:
            # При построении ребра разрешён переход из первой области во вторую,
            # но не обратное пересечение. Обратный маршрут инвертирует готовый путь.
            phase = phases[mask]
            edges = self.graph.tocoo()
            keep = phase[edges.row] <= phase[edges.col]
            self.graph = csr_matrix(
                (edges.data[keep], (edges.row[keep], edges.col[keep])), shape=g.shape
            )

    def snap(self, ij):
        return self.tree.query(ij)[1]

    def cover(self, seeds, n=None, radius=None):
        """Добавляем наиболее удалённые клетки. Номера областей идут по индексу центра."""
        seeds = list(seeds)
        if n is not None and not len(seeds) <= n <= len(self.ij):
            raise ValueError("Недопустимое количество центров")

        d = dijkstra(self.graph, indices=np.array(seeds), min_only=True)
        while len(seeds) < (n or len(self.ij)):
            if radius is not None and d.max() <= radius:
                break
            seeds.append(int(d.argmax()))
            d = np.minimum(d, dijkstra(self.graph, indices=seeds[-1]))
        _, _, src = dijkstra(
            self.graph, indices=np.array(seeds), min_only=True, return_predecessors=True
        )
        return np.array(seeds), np.searchsorted(np.sort(seeds), src)

    def path(self, u, v):
        _, p = dijkstra(self.graph, indices=u, return_predecessors=True)
        chain = [v]
        while chain[-1] != u:
            q = int(p[chain[-1]])
            if q < 0:
                raise ValueError("Несвязная пара")
            chain.append(q)
        return self.ij[chain[::-1]]


def persistence(mask):
    # Ячейки за границей решётки тоже непроходимы. Это важно при обрезке фрагмента.
    radius = nd.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * CELL
    c = gudhi.CubicalComplex(top_dimensional_cells=-radius)
    c.persistence()
    pairs, survivors = c.cofaces_of_persistence_pairs()
    a, b = pairs[0].T if pairs else (np.array([], int),) * 2
    v = radius.ravel(order="F")
    peaks = np.r_[survivors[0], a]
    lifetime = np.r_[v[survivors[0]], v[a] - v[b]]
    coords = np.stack(np.unravel_index(peaks, mask.shape, order="F"), axis=1)
    order = np.argsort(-lifetime)
    return radius, coords[order], lifetime[order]


def hierarchy(mask, limit=HALF / 2, spacing=6 * HALF):
    radius, peaks, life = persistence(mask)
    # Бессмертная компонента остаётся даже в узкой области без крупных пиков.
    keep = life >= limit
    keep[0] = True
    seeds = peaks[keep]
    marker = np.zeros(mask.shape, int)
    marker[tuple(seeds.T)] = np.arange(1, len(seeds) + 1)
    parents = watershed(-radius, marker, mask=mask, connectivity=1) - 1
    labels = np.full(mask.shape, -1, int)
    centers = []
    parent = []
    for j, p in enumerate(seeds):
        part = parents == j
        g = RasterGraph(part)
        s, owner = g.cover([g.index[tuple(p)]], radius=spacing)
        labels[part] = owner + len(centers)
        centers.extend(g.ij[np.sort(s)])
        parent.extend([j] * len(s))
    return labels, np.array(centers), parents, np.array(parent), radius, life


def partitions(mask, centers):
    g = RasterGraph(mask)
    seeds, _ = g.cover([g.snap(centers[0])], n=len(centers))
    out = {}
    for mode in ["euclid", "geo"]:
        l = np.full(mask.shape, -1, int)
        if mode == "euclid":
            l[mask] = cKDTree(g.ij[seeds]).query(g.ij)[1]
        else:
            _, l[mask] = g.cover(list(seeds), n=len(seeds))
        out[mode] = l
    return out


def adjacency(labels, radius):
    edges = {}
    for axis in (0, 1):
        next_l = next_cells(labels, axis)
        idx = np.argwhere((labels >= 0) & (next_l >= 0) & (labels != next_l))
        for x, y in idx:
            a, b = sorted([int(labels[x, y]), int(next_l[x, y])])
            edges.setdefault((a, b), []).append([int(x), int(y)])
    return [
        (a, b, max(uv, key=lambda p: radius[tuple(p)]), len(uv) * CELL)
        for (a, b), uv in sorted(edges.items())
    ]


def describe(labels, centers, parent, radius):
    edges = adjacency(labels, radius)
    nodes = []
    for i, c in enumerate(centers):
        here = np.argwhere(labels == i)
        ds = np.linalg.eigvalsh(np.cov(here.T)) if len(here) > 2 else np.ones(2)
        ratio = np.sqrt(ds[1] / max(0.1, ds[0]))
        neighbors = [a if b == i else b for a, b, _, _ in edges if i in (a, b)]
        opening = float(np.max(radius[labels == i]))
        kind = "end"
        if opening >= 2 * HALF and ratio <= 2:
            kind = "open"
        elif len(neighbors) >= 3:
            kind = "junction"
        elif len(neighbors) == 2:
            vec = centers[neighbors] - c
            vec = vec / np.linalg.norm(vec, axis=1)[:, None]
            kind = "turn" if vec[0] @ vec[1] > -np.sqrt(0.5) else "corridor"
        elif ratio > 2:
            kind = "corridor"
        nodes.append(
            {
                "i": i,
                "center": c.tolist(),
                "parent": int(parent[i]),
                "type": kind,
                "area": len(here) * CELL**2,
                "radius": opening,
                "aspect": float(ratio),
                "adj": neighbors,
            }
        )
    return nodes, edges


def crossing(states, cost, reps, i, j):
    """Кратчайший путь с единственным переходом i → j. Портал — последняя клетка i."""
    grid = RasterGraph((states == i) | (states == j), cost, phases=states == j)
    start, end = grid.index[tuple(reps[i])], grid.index[tuple(reps[j])]
    if start < 0 or end < 0:
        raise ValueError("Представитель вне области перехода")
    path = grid.path(start, end)
    cells = tuple(path.T)
    (change,) = np.flatnonzero(np.diff(states[cells]))
    w = cost[cells]
    return {
        "path": path.tolist(),
        "portal": path[change].tolist(),
        "length": (len(path) - 1) * CELL,
        "cost": float(CELL * (w[1:] + w[:-1]).sum() / 2),
    }


def build(stride=8):
    m = Map()
    masks = maps()
    dist = distance(m, stride=stride)
    # Область оценки мест шире графа движения.
    walk = component(dist <= 0.30)
    area = component(masks["contact"] | walk)
    labels, centers, parents, parent, radius, life = hierarchy(area)
    baseline = partitions(area, centers)
    nodes, edges = describe(labels, centers, parent, radius)
    # В графе перемещения разрешены только порталы, реально пересечённые связной полосой.
    # При разрезах области разными ветками сохраняем полноценный граф компонент.
    states = np.full(m.shape, -1, int)
    owners = []
    for i in range(len(centers)):
        l, n = nd.label(walk & (labels == i))
        states[l > 0] = l[l > 0] - 1 + len(owners)
        owners.extend([i] * n)
    reps = []
    for j, i in enumerate(owners):
        pts = np.argwhere(states == j)
        delta = dist[tuple(pts.T)]
        # Представитель области должен оставаться рядом с наблюдённой траекторией.
        reps.append(
            pts[
                np.argmin(
                    np.linalg.norm(pts - centers[i], axis=1) * CELL + delta**2 / CELL
                )
            ]
        )
    for tag, sigma in [
        ("short", None),
        ("medium", CELL),
        ("strict", CELL / 2),
        ("graph", 2 * CELL),
    ]:
        cost = np.ones(m.shape) if sigma is None else 1 + (dist / sigma) ** 2
        links = [
            {"a": i, "b": j, "width": width, **crossing(states, cost, reps, i, j)}
            for i, j, _, width in adjacency(states, radius)
        ]
        graph = {
            "nodes": nodes,
            "borders": edges,
            "parts": owners,
            "representatives": np.array(reps).tolist(),
            "links": links,
        }
        (H / (tag + ".json")).write_text(json.dumps(graph, indent=1) + "\n")
    np.savez(
        H / "regions.npz",
        labels=labels,
        parents=parents,
        centers=centers,
        states=states,
        radius=radius,
        life=life,
        dist=dist,
        **baseline,
    )
    print(H, len(centers), len(np.unique(parent)), len(owners), len(links), flush=True)


if __name__ == "__main__":
    build()
