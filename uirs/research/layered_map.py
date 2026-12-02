"""Явные связи между независимо хранимыми слоями карты.

Пути слоёв заданы относительно манифеста и ограничены его каталогом.
Загрузчик проверяет идентификаторы, но не читает и не копирует пиксели.
Оценочные аннотации не имеют здесь типа слоя: они не входят в карту метода.
"""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from dataclasses import dataclass, field
from typing import Any

from uirs.geometry.pose_edges import RelativePoseEdge
from uirs.topology import TopologicalMap
from uirs.research.lab import hash_file, write_json


class MapLayerError(ValueError):
    """Несогласованные ссылки или манифест карты."""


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
    """Не смешивать геометрию наблюдений со смежностью мест и маршрутов."""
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
        if "T_second_first" in edge:
            try:
                RelativePoseEdge.from_mapping(edge)
            except ValueError as exc:
                raise MapLayerError(str(exc)) from exc
    return value


def _read_manifest(manifest: Path) -> tuple[dict[str, Any], dict[str, str],
                                             dict[str, str], dict[str, str]]:
    """Проверить структуру манифеста и вернуть пути трёх групп слоёв."""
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
    for label, names in (("visual_graphs", visual_names), ("geometric_graphs", geometric_names)):
        if (not isinstance(names, dict) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in names.items())):
            raise MapLayerError(f"{label} must map names to layer paths")
    regular = {key: value for key, value in layers.items()
               if key not in ("visual_graphs", "geometric_graphs")}
    if any(not isinstance(value, str) for value in regular.values()):
        raise MapLayerError("Each layer path must be a string")
    return info, regular, visual_names, geometric_names


def _verify_layer_hashes(
    manifest: Path, info: dict[str, Any], paths: list[str],
) -> None:
    """Проверить v2-слои до их разбора; v1 сохраняет прежнюю проверку physical."""
    if info["schema_version"] == 2:
        checksums = info.get("layer_sha256")
        if not isinstance(checksums, dict) or set(checksums) != set(paths):
            raise MapLayerError("v2 requires a hash for every layer path")
        for name in paths:
            # _read_layer проверяет границы каталога до принятия файла.
            _read_layer(manifest.parent, name)
            if hash_file(manifest.parent / name) != checksums[name]:
                raise MapLayerError("Layer hash mismatch: " + name)
    elif "physical_map_sha256" in info.get("provenance", {}):
        physical_path = info["layers"].get("physical")
        if physical_path:
            _read_layer(manifest.parent, physical_path)
        if (physical_path and hash_file(manifest.parent / physical_path)
                != info["provenance"]["physical_map_sha256"]):
            raise MapLayerError("Physical layer hash mismatch")


def _physical_edges(value: dict[str, Any], place_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    """Проверить идентификаторы мест и метрические длины переходов."""
    edges = value.get("physical_edges", [])
    if not isinstance(edges, list):
        raise MapLayerError("Physical layer requires physical_edges list")
    for edge in edges:
        if not isinstance(edge, dict) or edge.get("source") not in place_ids or edge.get("target") not in place_ids:
            raise MapLayerError("Physical edge references unknown place")
        distance = edge.get("length_m")
        if (isinstance(distance, bool) or not isinstance(distance, (int, float))
                or not math.isfinite(distance) or distance <= 0):
            raise MapLayerError("Physical edge requires positive finite length_m")
    return edges


def _observations(value: dict[str, Any], place_ids: tuple[str, ...]) -> tuple[list[dict[str, Any]], set[str]]:
    """Проверить принадлежность и уникальность ID без чтения RGB-файлов."""
    frames = value.get("frames", [])
    if not isinstance(frames, list):
        raise MapLayerError("Observations layer requires frames list")
    seen: set[str] = set()
    for row in frames:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise MapLayerError("Observations require unique nonempty IDs")
        if row.get("place") not in place_ids:
            raise MapLayerError("Observation references unknown place")
        if not isinstance(row.get("rgb"), str) or not row["rgb"]:
            raise MapLayerError("Observation requires RGB path")
        seen.add(row["id"])
    return frames, seen


@dataclass(frozen=True)
class LayeredMap:
    """Загруженные слои карты с раздельной физической и визуальной семантикой."""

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
        """В маршрут входят только проверенные переходы, но не визуальные связи."""
        edges = []
        for edge in self.physical_edges:
            if edge.get("traversal_status") != "observed_both_directions":
                continue
            edges.append({**edge, "cost": edge["length_m"]})
        return TopologicalMap(list(self.places), edges)

    def visual_graph(self, name: str) -> tuple[tuple[float, ...], ...]:
        """Выбрать визуальную гипотезу по имени без создания маршрутных рёбер."""
        return self.visual_graphs[name]

    def geometric_graph(self, name: str) -> dict[str, Any]:
        """Выбрать граф с узлами по ID наблюдений."""
        return self.geometric_graphs[name]

    @classmethod
    def load(cls, manifest: Path) -> "LayeredMap":
        """Загрузить слои v1/v2 с хешами без чтения пикселей и GT."""
        info, regular, visual_names, geometric_names = _read_manifest(manifest)
        paths = list(regular.values()) + list(visual_names.values()) + list(geometric_names.values())
        _verify_layer_hashes(manifest, info, paths)
        data = {key: _read_layer(manifest.parent, value) for key, value in regular.items()}
        places = data["places"].get("areas")
        if not isinstance(places, list):
            raise MapLayerError("Places layer requires areas list")
        # Повторно используем проверку устойчивых ID и рёбер.
        TopologicalMap(places, [])
        ids = tuple(place["id"] for place in places)
        edges = _physical_edges(data.get("physical", {}), ids)
        observations, seen = _observations(data.get("observations", {}), ids)
        graphs = {}
        if "visual" in data:
            graphs["default"] = _visual_matrix(data["visual"], ids)
        for name, path in visual_names.items():
            graphs[name] = _visual_matrix(_read_layer(manifest.parent, path), ids)
        geometry = {name: _geometric_graph(_read_layer(manifest.parent, path), seen)
                    for name, path in geometric_names.items()}
        default_name = info.get("default_visual_graph", "default" if info["schema_version"] == 1 else None)
        if default_name is not None and default_name not in graphs:
            raise MapLayerError("Default visual graph is not listed")
        visual = graphs.get(default_name)
        return cls(tuple(places), tuple(edges), tuple(observations), visual, graphs, geometry)


def write_reference_observations(
    frames: list[dict[str, Any]], labels: list[dict[str, Any]], destination: Path
) -> None:
    """Связать метки reference-сессии с кадрами по устойчивому ID.

    При создании карты привилегированные метки назначают места. Позы, глубина
    и query-аннотации в карту локализации не копируются. RGB-пути остаются
    ссылками на существующие файлы, без повторного хранения изображений.
    """
    label_by_id = {row["id"]: row["place"] for row in labels}
    frame_ids = [row["id"] for row in frames]
    if len(label_by_id) != len(labels) or len(set(frame_ids)) != len(frames) or set(frame_ids) != set(label_by_id):
        raise MapLayerError("Reference frames and labels need matching unique IDs")
    output = [{"id": row["id"], "rgb": row["rgb"],
               "rgb_sha256": row["rgb_sha256"], "place": label_by_id[row["id"]]}
              for row in frames]
    write_json(destination, {"schema_version": 1, "frames": output})
