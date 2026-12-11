"""Cause-local compatibility graphs for competing visual place hypotheses."""

from dataclasses import dataclass
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Hypothesis:
    reference: int
    anchor: int
    place: int
    score: float
    inliers: int
    pose: np.ndarray


@dataclass(frozen=True)
class Limits:
    position_m: float
    angle_deg: float
    route_slack_m: float
    window_s: float


@dataclass(frozen=True)
class RouteBudget:
    distance: np.ndarray
    speed_mps: float


def project_places(positions, cameras, camera_places):
    """Measure distances to the two closest distinct places."""
    distances = cdist(positions, cameras)
    per_place = np.stack([distances[:, camera_places == p].min(axis=1) for p in np.unique(camera_places)], axis=1)
    order = np.argsort(per_place, axis=1, kind="stable")
    near = per_place[np.arange(len(positions)), order[:, 0]]
    margin = per_place[np.arange(len(positions)), order[:, 1]] - near if per_place.shape[1] > 1 else np.full_like(near, np.inf)
    return np.unique(camera_places)[order[:, 0]], near, margin


def planar(poses):
    """Keep X, Y and the orientation of the robot base in homogeneous SE(2)."""
    yaw = np.arctan2(poses[..., 1, 0], poses[..., 0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros((*poses.shape[:-2], 3, 3))
    out[..., 0, 0] = out[..., 1, 1] = c
    out[..., 1, 0], out[..., 0, 1] = s, -s
    out[..., :2, 2] = poses[..., :2, 3]
    out[..., 2, 2] = 1.
    return out


def consistency(frames, times, odom, paths, limits, index, mode, budget=None):
    """Do not connect alternatives from the same observation or use future frames."""
    low = np.searchsorted(times, times[index] - limits.window_s)
    graph = nx.Graph()
    graph.add_nodes_from((t, h.reference) for t in range(low, index + 1) for h in frames[t])
    evidence = []
    for i, j in combinations(range(low, index + 1), 2):
        if not frames[i] or not frames[j]:
            continue
        if budget is not None:
            length = budget.speed_mps * (times[j] - times[i])
        else:
            delta = np.linalg.solve(odom[i], odom[j])
            length = np.linalg.norm(np.diff(odom[i:j + 1, :2, 2], axis=0), axis=1).sum()
        path_distances = budget.distance if budget is not None else paths
        route_limit = length + limits.route_slack_m
        for a in frames[i]:
            for b in frames[j]:
                route_distance = path_distances[a.anchor, b.anchor]
                route = route_distance <= route_limit
                if budget is not None:
                    pos, angle, mutual = None, None, None
                    allowed = route
                else:
                    change = np.linalg.solve(a.pose, b.pose)
                    expected, observed = delta[:2, 2], change[:2, 2]
                    if mode == "joint_unsigned":
                        pos = abs(np.linalg.norm(expected) - np.linalg.norm(observed))
                    else:
                        pos = np.linalg.norm(expected - observed)
                    turn = delta[:2, :2].T @ change[:2, :2]
                    angle = abs(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))
                    mutual = bool(pos <= limits.position_m and angle <= limits.angle_deg)
                    allowed = {"route": route, "motion": mutual, "joint": route and mutual,
                               "joint_unsigned": route and mutual}[mode]
                pair = ((i, a.reference), (j, b.reference))
                if bool(allowed):
                    graph.add_edge(*pair)
                if j == index:
                    evidence.append((pair, None if pos is None else float(pos),
                                     None if angle is None else float(angle), bool(route), mutual,
                                     float(route_distance), float(route_limit)))
    return graph, evidence


def current_support(graph, index):
    """Keep one largest mutually compatible explanation for each current candidate."""
    winners = {}
    for clique in nx.find_cliques(graph):
        for node in clique:
            if node[0] == index:
                ordered = sorted(clique)
                best = winners.get(node[1], [])
                if len(ordered) > len(best) or (len(ordered) == len(best) and ordered < best):
                    winners[node[1]] = ordered
    return winners
