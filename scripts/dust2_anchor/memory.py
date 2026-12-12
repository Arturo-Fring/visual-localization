"""Причинная проверка физической достижимости по проверенным рёбрам."""

import heapq

import numpy as np


class Reachable:
    def __init__(self, m):
        self.xyz = np.asarray(m["xyz"])
        self.adj = [{} for _ in self.xyz]
        for u, v in m["edges"]:
            self.adj[u][v] = self.adj[v][u] = np.linalg.norm(self.xyz[u] - self.xyz[v])
        self.previous = None
        self.gap = 0

    def close(self, u, v, limit):
        dist = {u: 0}
        queue = [(0, u)]
        while queue:
            cost, i = heapq.heappop(queue)
            if i == v:
                return True
            if cost > dist[i]:
                continue
            for j, d in self.adj[i].items():
                if cost + d <= limit and cost + d < dist.get(j, np.inf):
                    dist[j] = cost + d
                    heapq.heappush(queue, (cost + d, j))
        return False

    def step(self, obs):
        self.gap += 1
        if obs["node"] < 0:
            return obs
        vertex = int(
            np.linalg.norm(self.xyz[:, :2] - obs["center"][:2], axis=1).argmin()
        )
        if (
            self.previous is not None
            and self.gap <= 12
            and not self.close(self.previous, vertex, 1.4 + 0.3 * self.gap)
        ):
            return {"node": -1, "n": 0, "decision": "unreachable"}
        self.previous = vertex
        self.gap = 0
        return obs
