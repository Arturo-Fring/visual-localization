"""Causal station decisions, independent of the scoring frame."""

import itertools
import json
import time

import networkx as nx
import numpy as np
from vision import angle


class Policy:
    def __init__(self, out):
        self.map = dict(np.load(out / "map.npz"))
        self.poses = self.map["poses"]
        self.component = self.map.get("component", np.zeros(len(self.poses), int))
        self.links = nx.Graph()
        self.links.add_nodes_from(range(len(self.poses)))
        self.transform = {}
        for edge in json.loads((out / "links.json").read_text()):
            i, j = edge["i"], edge["j"]
            T = np.array(edge["T"])
            self.links.add_edge(
                i, j, cost=0.01 + edge["residual"] + 1 / max(1, edge["inliers"]), **edge
            )
            self.transform[i, j] = T
            self.transform[j, i] = np.linalg.inv(T)
        self.local = {}
        self.last = None
        self.clip = None

    def neighbors(self, j):
        if j not in self.local:
            nearby = {j: np.eye(4)}
            paths = nx.single_source_dijkstra_path(
                self.links, j, cutoff=0.45, weight="cost"
            )
            for k, path in paths.items():
                T = np.eye(4)
                for a, b in itertools.pairwise(path):
                    T = T @ self.transform[a, b]
                nearby[k] = T
            self.local[j] = nearby
        return self.local[j]

    def predict(self, row, refs):
        if row["clip"] != self.clip:
            self.last = None
            self.clip = row["clip"]
        hs = row["h"]
        first = refs[row["attempts"][0]][0]
        output = {
            "retrieval": {
                "j": first,
                "address": first,
                "T": np.eye(4).tolist(),
                "score": 0,
            }
        }
        if not hs:
            self.last = None
            return output
        for h in hs:
            j = h["j"]
            T = np.asarray(h["T"])
            nearby = self.neighbors(j)
            h["support"] = []
            for g in hs:
                if g["j"] == j or g["j"] not in nearby:
                    continue
                delta = np.linalg.inv(T) @ nearby[g["j"]] @ g["T"]
                if np.linalg.norm(delta[:3, 3]) < 0.18 and angle(delta) < 9:
                    h["support"].append(g["j"])
            h["graph"] = h["score"] * (1 + 0.35 * min(3, len(set(h["support"]))))
            h["time"] = h["graph"]
            if self.last is not None and self.last["j"] in nearby:
                delta = np.linalg.inv(T) @ nearby[self.last["j"]] @ self.last["T"]
                if np.linalg.norm(delta[:3, 3]) < 0.65 and angle(delta) < 40:
                    h["time"] *= 1.6
        for mode, field in [
            ("isolated", "score"),
            ("local", "score"),
            ("global", "score"),
            ("graph", "graph"),
            ("stream", "time"),
        ]:
            h = max(hs, key=lambda r: r[field])
            if h[field] < 9 or h["n"] < 9 or h["area"] < 0.025:
                continue
            j = h["j"]
            p = np.array(h["T"])[:3, 3]
            if mode == "isolated":
                address = j
            elif mode == "global":
                point = self.poses[j, :3, :3] @ p + self.poses[j, :3, 3]
                dist = np.linalg.norm(self.poses[:, :3, 3] - point, axis=1)
                address = int(
                    np.argmin(
                        np.where(self.component == self.component[j], dist, np.inf)
                    )
                )
            else:
                neighborhood = self.neighbors(j)
                address = min(
                    neighborhood,
                    key=lambda k: np.linalg.norm(neighborhood[k][:3, 3] - p),
                )
            output[mode] = {
                "j": j,
                "address": address,
                "T": h["T"],
                "ref": h["ref"],
                "score": h[field],
            }
        self.last = output.get("stream")
        return output


def infer(path):
    report = json.loads(path.read_text())
    policy = Policy(path.parent)
    for row in report["rows"]:
        start = time.perf_counter()
        row["decisions"] = policy.predict(row, report["refs"])
        row["decision_seconds"] = time.perf_counter() - start
    return report
