"""Новые 2D–3D опоры из соседних панорам и независимых треков текущего RGB."""

from dataclasses import dataclass

import cv2
import numpy as np
from consensus import nearest, refine
from optical import correspond
from scipy.spatial import cKDTree
from visual import ROOT


def orientation(yaw, pitch):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.array([[s, -c, 0], [-c * b, -s * b, -a], [a * c, a * s, -b]])


def move(row, adj):
    out = row.copy()
    station = int(row[0])
    target = nearest(adj, station, row[3:6])
    transform = adj[target][station]
    out[0] = target
    out[3:6] = transform(row[3:6])
    out[6] += transform.yaw
    return out


def distance(adj, x, y):
    # Прямое измерение предпочтительно. Если камеры не соседи, сводим их к общему узлу.
    i, j = int(x[0]), int(y[0])
    row = adj[i]
    if j in row:
        return np.linalg.norm(row[j](y[3:6]) - x[3:6])
    other = adj[j]
    shared = row.keys() & other.keys()
    if not shared:
        return np.inf
    k = min(
        shared,
        key=lambda k: (
            np.linalg.norm(row[k].t - x[3:6]) + np.linalg.norm(other[k].t - y[3:6])
        ),
    )
    return np.linalg.norm(adj[k][i](x[3:6]) - adj[k][j](y[3:6]))


@dataclass
class Proposal:
    pose: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    xyz: np.ndarray
    residual: np.ndarray
    sources: np.ndarray
    rotation: np.ndarray | None = None


class Surface:
    def __init__(self, adj, room=None):
        self.adj = adj
        if room is None:
            self.probes = np.load(ROOT / "tiles.npz")["p"]
            self.K = np.load(ROOT / "K.npy")
        else:
            self.probes = room.probes
            self.K = room.K
        self.inv = np.linalg.inv(self.K).T

    def lift(self, state, p, count):
        # Луч в прошлом изображении пересекаем с локальным облаком обследования.
        # При наложении поверхностей используем медиану ближайших отсчётов.
        near = self.adj[int(state[0])]
        center = state[3:6]
        rot = orientation(*state[6:8])
        nodes = sorted(near, key=lambda j: np.linalg.norm(near[j].t - center))[:count]
        projected = []
        for j in nodes:
            rel = near[j]
            mat = rel.r.T @ rot.T
            pc = self.probes[j] @ mat + (rel.t - center) @ rot.T
            valid = (
                (pc[:, 2] > 0.18)
                & (pc[:, 2] < 15)
                & (np.abs(pc[:, 0]) < pc[:, 2])
                & (np.abs(pc[:, 1]) < 0.75 * pc[:, 2])
            )
            projected.append(pc[valid])
        cloud = np.vstack(projected)
        if len(cloud) < 3:
            return None
        screen = cloud @ self.K.T
        dist, idx = cKDTree(screen[:, :2] / screen[:, 2:]).query(p, k=3)
        ok = dist[:, 0] < 12
        if ok.sum() < 6:
            return None
        z = np.median(cloud[idx[ok], 2], axis=1)
        rays = np.c_[p[ok], np.ones(len(z))] @ self.inv
        sources = np.repeat(nodes, list(map(len, projected)))[idx[ok, 0]]
        return ok, (rays * z[:, None]) @ rot + center, sources

    def propose(self, prev, edges, count):
        if len(edges) < 6:
            return None
        lift = self.lift(prev, edges[:, :2], count)
        if lift is None:
            return None
        ok, xyz, stations = lift
        start = edges[ok, :2]
        end = np.ascontiguousarray(edges[ok, 2:])
        ok, r, t, idx = cv2.solvePnPRansac(
            xyz,
            end,
            self.K,
            None,
            iterationsCount=120,
            reprojectionError=3.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_AP3P,
        )
        if not ok or len(idx) < 6:
            return None
        keep = idx.ravel()
        r, t = cv2.solvePnPRefineLM(xyz[keep], end[keep], self.K, None, r, t)
        rot = cv2.Rodrigues(r)[0]
        c = -rot.T @ t.ravel()
        if not np.isfinite(c).all() or -rot[1, 2] < 0.85:
            return None
        real = xyz @ rot.T + t.T
        pix = real @ self.K.T
        residual = np.linalg.norm(pix[:, :2] / pix[:, 2:].clip(0.01) - end, axis=1)
        good = (residual < 3) & (real[:, 2] > 0.1)
        if good.sum() < 6:
            return None
        out = np.zeros_like(prev)
        out[0] = prev[0]
        out[1:3] = -1
        out[3:6] = c
        out[6:8] = np.arctan2(rot[2, 1], rot[2, 0]), np.arcsin(-rot[2, 2])
        out[8:11] = good.sum(), len(end), np.median(residual[good])
        out[14] = cv2.contourArea(cv2.convexHull(end[good])) / (480 * 360)
        out[17] = len(np.unique(stations[good]))
        return Proposal(out, start, end, xyz, residual, stations, rot)


class Transport:
    """Сохраняем только опору для запроса нового измерения. Прогноз не публикуется."""

    def __init__(self, surface, base, count=3, mode="full", minimum=6, horizon=1.5):
        self.surface = surface
        self.g = surface.adj
        self.base = base
        self.mode = mode
        self.count = count
        self.minimum = minimum
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.prev = None
        self.confirmed = False
        self.age = 0.0
        self.gap = 0.0
        self.frame = None
        self.last = None

    def step(self, h, score, dt, edges=None, gray=None, fetch=None, frame=None):
        self.proposal = None
        self.stats = np.zeros(8)
        prev = self.prev
        dt = dt + self.gap
        good = np.flatnonzero(score >= 0)
        leader = int(np.argmax(score)) if len(good) else -1
        best = h[leader].copy() if leader >= 0 else None
        if best is not None:
            best[3:6], _ = refine(self.base, h, score, leader)
        selected = best
        reason = 1 if best is not None else 0
        consistent = (
            prev is not None
            and best is not None
            and distance(self.g, prev, best) <= 0.5 + dt
        )
        if (
            prev is not None
            and (self.confirmed or self.mode == "raw")
            and not consistent
        ):
            if self.gap and fetch is not None:
                edges = correspond(fetch(self.frame), fetch(frame))
            if edges is None:
                edges = correspond(self.last, gray)
            self.stats[0] = len(edges)
            self.proposal = self.surface.propose(prev, edges, self.count)
            if self.proposal is not None:
                x = self.proposal.pose
                n, m, e = x[8:11]
                jump = np.linalg.norm(x[3:6] - prev[3:6])
                self.stats[1:] = [n, m, e, jump, x[14], x[17], self.age + dt]
                # Удерживаем ветвь только с текущей оценкой движения и большинством инлайеров.
                # Односторонняя проверка большинства по статистике Скора.
                # Треки зависимы, поэтому это фильтр, а не строгая гарантия риска.
                majority = (2 * n - m) > 1.645 * np.sqrt(m)
                valid = (
                    majority
                    and n >= self.minimum
                    and jump <= 0.5 + dt
                    and self.age + dt <= self.horizon
                )
                if self.mode == "raw":
                    valid = (
                        n >= 12
                        and 2 * n > m
                        and jump <= 0.5 + dt
                        and self.age + dt <= self.horizon
                    )
                if valid:
                    agreed = [j for j in good if distance(self.g, x, h[j]) <= 0.5]
                    if agreed and self.mode != "only_flow":
                        leader = max(agreed, key=lambda j: score[j])
                        selected = h[leader].copy()
                        selected[3:6], _ = refine(self.base, h, score, leader)
                        reason = 2
                    elif self.mode in ("veto", "fresh_veto"):
                        selected = None
                        reason = 4
                    else:
                        selected = x
                        reason = 3
                    if reason in (3, 4):
                        leader = -1
        # При отказе разрешено повторное измерение от последнего видимого кадра.
        # При конфликте двух ветвей не выдаём первой из них право продлевать саму себя.
        if (
            self.mode not in ("raw", "pair", "unique")
            and selected is None
            and self.confirmed
            and self.age + dt < self.horizon
        ):
            self.gap = dt
        else:
            self.age = self.age + dt if reason == 3 else 0.0
            self.gap = 0.0
            trusted = self.confirmed or self.mode in ("raw", "pair", "gap")
            if consistent and not trusted:
                trusted = all(distance(self.g, best, h[j]) <= 0.5 for j in good)
                if self.mode in ("fresh", "fresh_veto"):
                    trusted = trusted and any(h[j, 22] == 0 for j in good)
            self.confirmed = (consistent and trusted) or reason in (2, 3)
            self.last = gray
            self.frame = frame
            self.prev = move(selected, self.g) if selected is not None else None
        self.reason = reason
        self.index = leader
        return selected
