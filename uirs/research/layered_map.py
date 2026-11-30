"""Small, explicit links between independently stored map layers.

Layer paths are relative to the manifest and confined to its directory. The
loader validates identities, but does not read or copy image pixels. Evaluation
annotations deliberately have no layer type here: they are not map inputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from dataclasses import dataclass, field
from typing import Any

from uirs.topology import TopologicalMap
from uirs.research.lab import hash_file, write_json


class MapLayerError(ValueError):
    """Inconsistent map manifest or layer references."""


def _read_layer(root: Path, name: str) -> dict[str, Any]:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise MapLayerError(f"Layer path must be relative within map directory: {name}")
    resolved = (root / name).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise MapLayerError(f"Layer path must stay within map directory: {name}")
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MapLayerError(f"Cannot read map layer {name}: {exc}") from exc
    if not isinstance(value, dict):
        raise MapLayerError(f"Map layer {name} must be an object")
    return value


def _visual_matrix(value: dict[str, Any], place_ids: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
    nodes = value.get("nodes")
    if nodes != list(place_ids):
        raise MapLayerError("Visual graph nodes must match place IDs in order")
    raw = value.get("visual_adjacency")
    count = len(place_ids)
    if not isinstance(raw, list) or len(raw) != count:
        raise MapLayerError("Visual adjacency has invalid dimensions")
    matrix = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != count:
            raise MapLayerError("Visual adjacency has invalid dimensions")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
               not math.isfinite(x) or x < 0 for x in row) or row[i] != 0:
            raise MapLayerError("Visual adjacency requires finite nonnegative weights and zero diagonal")
        matrix.append(tuple(float(x) for x in row))
    if any(abs(matrix[i][j] - matrix[j][i]) > 1e-9
           for i in range(count) for j in range(i + 1, count)):
        raise MapLayerError("Visual adjacency must be symmetric")
    return tuple(matrix)


def _geometric_graph(value: dict[str, Any], observation_ids: set[str]) -> dict[str, Any]:
    """Keep observation geometry distinct from place and route adjacency."""
    nodes, edges = value.get("nodes"), value.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise MapLayerError("Geometric graph requires nodes and edges lists")
    ids = [node.get("id") for node in nodes if isinstance(node, dict)]
    if len(ids) != len(nodes) or len(set(ids)) != len(ids) or set(ids) - observation_ids:
        raise MapLayerError("Geometric graph references unknown observation")
    for edge in edges:
        if (not isinstance(edge, dict) or edge.get("source") not in ids or
                edge.get("target") not in ids or edge.get("source") == edge.get("target")):
            raise MapLayerError("Geometric edge references unknown observation")
        if "shared_points" in edge and (type(edge["shared_points"]) is not int or edge["shared_points"] <= 0):
            raise MapLayerError("shared_points must be a positive count")
    return value


@dataclass(frozen=True)
class LayeredMap:
    """Loaded views of one map, with physical and visual semantics kept apart."""

    places: tuple[dict[str, Any], ...]
    physical_edges: tuple[dict[str, Any], ...]
    observations: tuple[dict[str, Any], ...]
    visual_adjacency: tuple[tuple[float, ...], ...] | None
    visual_graphs: dict[str, tuple[tuple[float, ...], ...]] = field(default_factory=dict)
    geometric_graphs: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def place_ids(self) -> tuple[str, ...]:
        return tuple(place["id"] for place in self.places)

    @property
    def physical_graph(self) -> TopologicalMap:
        """Only verified traversals become route edges; visual edges never enter."""
        edges = []
        for edge in self.physical_edges:
            if edge.get("traversal_status") != "observed_both_directions":
                continue
            edges.append({**edge, "cost": edge["length_m"]})
        return TopologicalMap(list(self.places), edges)

    def visual_graph(self, name: str) -> tuple[tuple[float, ...], ...]:
        """Select a visual hypothesis by identity; it never creates route edges."""
        return self.visual_graphs[name]

    def geometric_graph(self, name: str) -> dict[str, Any]:
        """Select a named graph whose nodes are observation IDs."""
        return self.geometric_graphs[name]

    @classmethod
    def load(cls, manifest: Path) -> "LayeredMap":
        """Load v1 or hashed v2 layers without reading image pixels or GT."""
        try:
            info = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MapLayerError(f"Cannot read map manifest: {exc}") from exc
        if not isinstance(info, dict) or info.get("schema_version") not in (1, 2):
            raise MapLayerError("Expected layered map schema_version 1 or 2")
        version = info["schema_version"]
        layers = info.get("layers")
        if not isinstance(layers, dict) or "places" not in layers:
            raise MapLayerError("Map requires a places layer")
        allowed = {"places", "physical", "observations", "visual" if version == 1 else "visual_graphs"}
        if version == 2:
            allowed.add("geometric_graphs")
        if set(layers) - allowed:
            raise MapLayerError("Unknown layer type")
        visual_names = layers.get("visual_graphs", {}) if version == 2 else {}
        geometric_names = layers.get("geometric_graphs", {}) if version == 2 else {}
        if version == 2 and (not isinstance(visual_names, dict) or
                             any(not isinstance(key, str) or not key or not isinstance(value, str)
                                 for key, value in visual_names.items())):
            raise MapLayerError("visual_graphs must map names to layer paths")
        if version == 2 and (not isinstance(geometric_names, dict) or
                             any(not isinstance(key, str) or not key or not isinstance(value, str)
                                 for key, value in geometric_names.items())):
            raise MapLayerError("geometric_graphs must map names to layer paths")
        regular = {key: value for key, value in layers.items()
                   if key not in ("visual_graphs", "geometric_graphs")}
        if any(not isinstance(value, str) for value in regular.values()):
            raise MapLayerError("Each layer path must be a string")
        paths = list(regular.values()) + list(visual_names.values()) + list(geometric_names.values())
        if version == 2:
            checksums = info.get("layer_sha256")
            if not isinstance(checksums, dict) or set(checksums) != set(paths):
                raise MapLayerError("v2 requires a hash for every layer path")
            for name in paths:
                # _read_layer checks confinement before any file is accepted.
                _read_layer(manifest.parent, name)
                if hash_file(manifest.parent / name) != checksums[name]:
                    raise MapLayerError("Layer hash mismatch: " + name)
        data = {key: _read_layer(manifest.parent, value) for key, value in regular.items()}
        if version == 1 and "physical_map_sha256" in info.get("provenance", {}):
            physical_path = layers.get("physical")
            if physical_path and hash_file(manifest.parent / physical_path) != info["provenance"]["physical_map_sha256"]:
                raise MapLayerError("Physical layer hash mismatch")
        places = data["places"].get("areas")
        if not isinstance(places, list):
            raise MapLayerError("Places layer requires areas list")
        # Reuse the existing stable-ID/edge validation instead of duplicating it.
        TopologicalMap(places, [])
        ids = tuple(place["id"] for place in places)
        edges = data.get("physical", {}).get("physical_edges", [])
        if not isinstance(edges, list):
            raise MapLayerError("Physical layer requires physical_edges list")
        for edge in edges:
            if not isinstance(edge, dict) or edge.get("source") not in ids or edge.get("target") not in ids:
                raise MapLayerError("Physical edge references unknown place")
            distance = edge.get("length_m")
            if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance <= 0:
                raise MapLayerError("Physical edge requires positive finite length_m")
        observations = data.get("observations", {}).get("frames", [])
        if not isinstance(observations, list):
            raise MapLayerError("Observations layer requires frames list")
        seen: set[str] = set()
        for row in observations:
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
                raise MapLayerError("Observations require unique nonempty IDs")
            if row.get("place") not in ids:
                raise MapLayerError("Observation references unknown place")
            if not isinstance(row.get("rgb"), str) or not row["rgb"]:
                raise MapLayerError("Observation requires RGB path")
            seen.add(row["id"])
        graphs = {}
        if "visual" in data:
            graphs["default"] = _visual_matrix(data["visual"], ids)
        for name, path in visual_names.items():
            graphs[name] = _visual_matrix(_read_layer(manifest.parent, path), ids)
        geometry = {name: _geometric_graph(_read_layer(manifest.parent, path), seen)
                    for name, path in geometric_names.items()}
        default_name = info.get("default_visual_graph", "default" if version == 1 else None)
        if default_name is not None and default_name not in graphs:
            raise MapLayerError("Default visual graph is not listed")
        visual = graphs.get(default_name)
        return cls(tuple(places), tuple(edges), tuple(observations), visual, graphs, geometry)


def write_reference_observations(
    frames: list[dict[str, Any]], labels: list[dict[str, Any]], destination: Path
) -> None:
    """Join only reference-session labels to sensor rows by stable frame ID.

    Authoring uses privileged labels to assign a place. Pose, depth and query
    annotations are never copied into the localization map. RGB paths are
    retained as references to existing files, so this adds no image copies.
    """
    label_by_id = {row["id"]: row["place"] for row in labels}
    frame_ids = [row["id"] for row in frames]
    if len(label_by_id) != len(labels) or len(set(frame_ids)) != len(frames) or set(frame_ids) != set(label_by_id):
        raise MapLayerError("Reference frames and labels need matching unique IDs")
    output = [{"id": row["id"], "rgb": row["rgb"],
               "rgb_sha256": row["rgb_sha256"], "place": label_by_id[row["id"]]}
              for row in frames]
    write_json(destination, {"schema_version": 1, "frames": output})
