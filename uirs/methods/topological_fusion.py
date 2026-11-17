"""Causal topological place filter: visual likelihood + wheel-odometry travel.

Works on a validated graph of places. NOT metric map/pose correction.
No ROS, GPU, CV or ground-truth dependencies.
"""
from __future__ import annotations

import bisect
import math


def softmax_scores(scores: list[float], temperature: float) -> list[float]:
    """Transform similarity scores into relative *pseudo*-likelihoods."""
    if temperature <= 0 or not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid scores or temperature")
    shift = max(scores)
    values = [math.exp((s-shift)/temperature) for s in scores]
    return [v / sum(values) for v in values]


def odometry_travel(rows: list[dict], start: float, end: float) -> float:
    """Path length from consecutive wheel-odom positions within time interval.

    A near-same initial/final pose still counts as motion when a robot drives
    away and comes back. Interpolates endpoints; input rows must be ordered.
    """
    if end < start or not rows:
        raise ValueError("Bad odometry timestamps")
    times = [float(r["stamp"]) for r in rows]
    if times != sorted(times) or len(set(times)) != len(times):
        raise ValueError("Odometry timestamps must be strictly increasing")

    def position(t):
        j = bisect.bisect_left(times, t)
        if j == 0:
            if abs(times[0] - t) > 0.5:
                raise ValueError("Odom absent near frame timestamp")
            return float(rows[0]["x"]), float(rows[0]["y"])
        if j == len(times):
            if abs(times[-1] - t) > 0.5:
                raise ValueError("Odom absent near frame timestamp")
            return float(rows[-1]["x"]), float(rows[-1]["y"])
        if times[j] == t:
            return float(rows[j]["x"]), float(rows[j]["y"])
        ratio = (t-times[j-1]) / (times[j]-times[j-1])
        return (float(rows[j-1]["x"]) * (1-ratio) + float(rows[j]["x"]) * ratio,
                float(rows[j-1]["y"]) * (1-ratio) + float(rows[j]["y"]) * ratio)

    points = [position(start)]
    for row, t in zip(rows, times):
        if start < t < end:
            points.append((float(row["x"]), float(row["y"])))
    points.append(position(end))
    return sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(points, points[1:]))


class CausalPlaceFilter:
    """No true starting node; uniform initial state; never peeks at future."""

    def __init__(self, graph, *, mode: str, temperature: float,
                 stationary_stay: float = 0.96,
                 motion_scale: float = 1.0,
                 relocalization: float = 0.02):
        if mode not in ("image", "graph", "odometry"):
            raise ValueError("mode must be image/graph/odometry")
        if not (0 < stationary_stay < 1 and 0 <= relocalization < 1 and motion_scale > 0):
            raise ValueError("Invalid filter parameters")
        self.nodes = tuple(sorted(graph.nodes))
        self.graph = graph
        self.mode = mode
        self.temperature = temperature
        self.stationary_stay = stationary_stay
        self.motion_scale = motion_scale
        self.relocalization = relocalization
        self.previous = None

    def update(self, score_by_node: dict[str,float], *, distance_m: float) -> dict[str,float]:
        if set(score_by_node) != set(self.nodes):
            raise ValueError("Score nodes do not match map nodes")
        if not math.isfinite(distance_m) or distance_m < 0:
            raise ValueError("Negative or invalid travel distance")
        likelihood = softmax_scores(
            [float(score_by_node[n]) for n in self.nodes], self.temperature)
        n = len(self.nodes)
        uniform = [1.0 / n] * n
        prior = uniform[:] if self.previous is None or self.mode == "image" else [0.0]*n
        if self.previous is not None and self.mode != "image":
            idx = {name: i for i, name in enumerate(self.nodes)}
            for i, node in enumerate(self.nodes):
                neighbors = self.graph.adjacency[node]
                if not neighbors:
                    prior[i] += self.previous[i]
                    continue
                if self.mode == "graph":
                    probability = 1 - self.stationary_stay
                else:
                    nearest_edge = min(neighbors.values())
                    probability = min(0.65, self.motion_scale * distance_m / nearest_edge)
                prior[i] += self.previous[i] * (1-probability)
                share = self.previous[i] * probability / len(neighbors)
                for neighbor in neighbors:
                    prior[idx[neighbor]] += share
            prior = [(1-self.relocalization)*v + self.relocalization/n for v in prior]
        weighted = [a*b for a,b in zip(prior,likelihood)]
        norm = sum(weighted)
        if norm <= 0:
            raise FloatingPointError("Posterior collapsed")
        self.previous = [v/norm for v in weighted]
        return dict(zip(self.nodes, self.previous))
