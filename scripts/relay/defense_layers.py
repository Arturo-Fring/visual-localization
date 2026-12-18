"""Дополнительные слои готового прогона. Никаких изменений решений Relay."""

import numpy as np
import rerun as rr
from palette import BLUE, GOLD, MINT, PURPLE, RED, WHITE
from route_review import clearance, samples
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from spatial import dots, lines
from visual import ROOT


def floor_xyz(grid, ij, lift):
    return np.c_[grid["origin"] + ij * 0.05, grid["floor"][tuple(ij.T)] + lift]


def square(center, half):
    return center + half * np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 0]]
    )


def physical(key, planner, grid, route, rad):
    """Фактические рёбра поиска, внешняя проверка и габарит в критической точке."""
    road = planner.road
    xyz = floor_xyz(grid, road.ij, 0.19)
    pairs = np.stack([road.a, road.b], axis=1)
    ij = road.ij[pairs]
    valid = clearance(key, road.ij) >= 0.45
    middle = clearance(key, ij.mean(axis=1)) >= 0.45
    good = valid[pairs].all(axis=1) & middle
    for name, mask, col in [("допуск", good, MINT), ("конфликт", ~good, RED)]:
        lines(
            "сетка/" + name,
            xyz[pairs[mask]],
            col,
            0.006 if name == "допуск" else 0.015,
            i=ij[mask, 0, 0],
            j=ij[mask, 0, 1],
            midpoint_ok=middle[mask],
        )
    cells = np.array(route["cells"])
    chain = samples(cells)
    d = clearance(key, chain)
    k = int(np.nanargmin(d))
    center = floor_xyz(grid, cells, 0.24)[k // 2]
    center[:2] = planner.origin + chain[k] * 0.05
    lines("габарит/корпус", [square(center, planner.limit)], GOLD, 0.019)
    lines("габарит/растр", [square(center + [0, 0, 0.04], 0.45)], WHITE, 0.008)
    dots(
        "габарит/минимум",
        [center],
        RED if d[k] < 0.45 else MINT,
        rad * 2,
        sample=[k],
        i=[chain[k, 0]],
        j=[chain[k, 1]],
        clearance_m=[d[k]],
    )
    return center


class Playback:
    """Результат на такте, точная привязка к клетке и путь к общей цели."""

    def __init__(self, planner, route, grid, rad):
        self.p = planner
        self.grid = grid
        self.rad = rad
        self.goal = route["goal"]
        self.target = planner.goals[self.goal]
        self.dist, self.prev = dijkstra(
            planner.road.graph, indices=self.target, return_predecessors=True
        )
        with np.load(ROOT / f"optical_room-{planner.site}.npz") as cache:
            self.edges, self.off = cache["edges"], cache["off"]

    def address(self, h):
        p = self.p
        rr.log("зал/привязка", rr.Clear(recursive=True))
        start = p.start(h)
        if start is None:
            return False
        cell = p.road.ij[start]
        center = floor_xyz(self.grid, cell[None], 0.24)[0]
        rr.log(
            "зал/привязка/ячейка",
            rr.Points3D(
                [center],
                colors=MINT,
                radii=0.052,
                labels=[f"M{h['place']}"],
                show_labels=True,
            ),
            rr.AnyValues(
                i=[cell[0]],
                j=[cell[1]],
                offset_m=[np.linalg.norm(center[:2] - h["xyz"][:2])],
            ),
        )
        rr.log(
            "зал/привязка/корпус",
            rr.LineStrips3D([square(center, p.limit)], colors=GOLD, radii=0.019),
        )
        if not np.isfinite(self.dist[start]):
            return False
        path = [start]
        while path[-1] != self.target:
            v = self.prev[path[-1]]
            assert v >= 0 and self.dist[v] < self.dist[path[-1]]
            path.append(v)
        xyz = floor_xyz(self.grid, p.road.ij[path], 0.31)
        if len(path) > 1:
            rr.log(
                "зал/привязка/маршрут",
                rr.LineStrips3D([xyz], colors=MINT, radii=self.rad * 2.2),
                rr.AnyValues(goal=[self.goal], meters=[0.05 * (len(path) - 1)]),
            )
        rr.log(
            "зал/привязка/цель",
            rr.Points3D(
                xyz[-1:],
                colors=PURPLE,
                radii=0.085,
                labels=[f"M{self.goal}"],
                show_labels=True,
            ),
        )
        return True

    def motion(self, row, i):
        # Кэш optical содержит все двусторонние пары Ши–Томаси, включая пары,
        # которые не понадобились. Сохраняем именно опубликованные опоры Fresh.
        rr.log("запрос/поток", rr.Clear(recursive=True))
        seg = self.edges[self.off[i] : self.off[i + 1]].reshape(-1, 2, 2)
        h = row["h"]
        fresh = h and h["source"] == "transport"
        support = row["support"]
        used = np.zeros(len(seg), dtype=bool)
        if fresh:
            dist, idx = cKDTree(seg[:, 1]).query(support["uv"])
            assert np.max(dist) < 1e-4 and len(idx) == h["inliers"]
            used[idx] = True
            assert used.sum() == len(idx)
        for tag, mask, col in [("LK", ~used, GOLD), ("Fresh", used, MINT)]:
            if not mask.any():
                continue
            tracks = seg[mask]
            rr.log(
                "запрос/поток/" + tag,
                rr.LineStrips2D(
                    tracks, colors=col, radii=1.1 if tag == "Fresh" else 0.65
                ),
                rr.AnyValues(track=np.flatnonzero(mask)),
            )
            rr.log(
                "запрос/поток/" + tag + "/конец",
                rr.Points2D(
                    tracks[:, 1], colors=col, radii=2.6 if tag == "Fresh" else 1.4
                ),
            )
        return len(seg), int(used.sum())
