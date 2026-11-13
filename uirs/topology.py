"""Validated physical topological maps, image-reference metadata and routing.

Navigation edges represent *verified traversability*, never VPR similarity.
This module neither estimates metric pose nor commands robot movement.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class MapFormatError(ValueError):
    """The map or reference manifest is inconsistent or malformed."""


class NoRouteError(ValueError):
    """The start and goal are known, but no directed path connects them."""


@dataclass(frozen=True)
class Route:
    node_ids: tuple[str, ...]
    total_cost: float


@dataclass(frozen=True)
class ImageReference:
    image_path: str
    node_id: str
    camera_yaw_deg: float
    run_id: str
    timestamp: str = ""


class TopologicalMap:
    """Physical navigation graph with positive weights and optional one-way edges."""

    def __init__(self, nodes: list[dict], edges: list[dict]):
        if not isinstance(nodes, list) or not nodes:
            raise MapFormatError("nodes must be a non-empty list")
        if not isinstance(edges, list):
            raise MapFormatError("edges must be a list")

        self.nodes: dict[str, dict] = {}
        for i, item in enumerate(nodes):
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise MapFormatError(f"nodes[{i}] requires string id")
            node_id = item["id"].strip()
            if not node_id or node_id != item["id"]:
                raise MapFormatError(f"nodes[{i}] has invalid id")
            if node_id in self.nodes:
                raise MapFormatError(f"duplicate node: {node_id}")
            self.nodes[node_id] = dict(item)

        self.adjacency: dict[str, dict[str, float]] = {node: {} for node in self.nodes}
        self.edges: list[dict] = []
        registered: set[tuple[str, str]] = set()
        for i, item in enumerate(edges):
            if not isinstance(item, dict):
                raise MapFormatError(f"edges[{i}] must be an object")
            a, b = item.get("source"), item.get("target")
            if not isinstance(a, str) or not isinstance(b, str) or a not in self.nodes or b not in self.nodes:
                raise MapFormatError(f"edges[{i}] references unknown node")
            if a == b:
                raise MapFormatError(f"edges[{i}] is a self-loop")
            raw_cost = item.get("cost")
            if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
                raise MapFormatError(f"edges[{i}] cost must be a positive number")
            cost = float(raw_cost)
            if not math.isfinite(cost) or cost <= 0:
                raise MapFormatError(f"edges[{i}] cost must be finite and positive")
            bidirectional = item.get("bidirectional", True)
            if not isinstance(bidirectional, bool):
                raise MapFormatError(f"edges[{i}] bidirectional must be boolean")
            directions = [(a, b), (b, a)] if bidirectional else [(a, b)]
            if any(d in registered for d in directions):
                raise MapFormatError(f"edges[{i}] duplicates an existing directed connection")
            for start, end in directions:
                self.adjacency[start][end] = cost
                registered.add((start, end))
            self.edges.append(dict(item))

    @classmethod
    def from_file(cls, path: str | Path) -> "TopologicalMap":
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise MapFormatError("map root must be an object")
        if data.get("schema_version") != 1:
            raise MapFormatError("expected schema_version = 1")
        return cls(data.get("nodes"), data.get("edges"))

    def has_connection(self, start: str, goal: str) -> bool:
        return goal in self.adjacency.get(start, {})

    def shortest_path(self, start: str, goal: str) -> Route:
        if start not in self.nodes:
            raise KeyError(f"unknown start node: {start}")
        if goal not in self.nodes:
            raise KeyError(f"unknown goal node: {goal}")
        if start == goal:
            return Route((start,), 0.0)

        best: dict[str, float] = {start: 0.0}
        previous: dict[str, str] = {}
        queue: list[tuple[float, str]] = [(0.0, start)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance > best[node]:
                continue
            if node == goal:
                break
            for neighbor, weight in sorted(self.adjacency[node].items()):
                alternative = distance + weight
                if alternative < best.get(neighbor, math.inf):
                    best[neighbor] = alternative
                    previous[neighbor] = node
                    heapq.heappush(queue, (alternative, neighbor))
        if goal not in best:
            raise NoRouteError(f"no traversable path: {start} -> {goal}")
        nodes = [goal]
        while nodes[-1] != start:
            nodes.append(previous[nodes[-1]])
        nodes.reverse()
        return Route(tuple(nodes), best[goal])


def load_references(
    path: str | Path, graph: TopologicalMap, *, check_images: bool = False
) -> list[ImageReference]:
    """Validate a reference manifest; images remain outside the Git repository.

    `image_path` is relative to the manifest directory. This checks *metadata*
    only, unless `check_images=True`; it does not load or embed images.
    """
    manifest = Path(path)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_path", "node_id", "camera_yaw_deg", "run_id"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise MapFormatError(f"reference CSV must contain {sorted(required)}")
        seen: set[str] = set()
        references: list[ImageReference] = []
        for row_number, row in enumerate(reader, start=2):
            image = (row.get("image_path") or "").strip()
            node = (row.get("node_id") or "").strip()
            run_id = (row.get("run_id") or "").strip()
            relative = PurePosixPath(image.replace("\\", "/"))
            if not image or relative.is_absolute() or ".." in relative.parts or image.startswith("\\"):
                raise MapFormatError(f"references.csv:{row_number}: invalid image_path")
            if image in seen:
                raise MapFormatError(f"references.csv:{row_number}: duplicate image_path")
            if node not in graph.nodes:
                raise MapFormatError(f"references.csv:{row_number}: unknown node {node!r}")
            if not run_id:
                raise MapFormatError(f"references.csv:{row_number}: run_id is required")
            try:
                yaw = float(row.get("camera_yaw_deg") or "")
            except (ValueError, TypeError) as exc:
                raise MapFormatError(f"references.csv:{row_number}: invalid camera yaw") from exc
            if not math.isfinite(yaw):
                raise MapFormatError(f"references.csv:{row_number}: non-finite camera yaw")
            if check_images and not (manifest.parent / relative).is_file():
                raise MapFormatError(f"references.csv:{row_number}: image not found: {image}")
            references.append(ImageReference(image, node, yaw % 360.0, run_id,
                                             (row.get("timestamp") or "").strip()))
            seen.add(image)
    return references