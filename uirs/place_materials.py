"""Metadata linking known places to images, descriptors, geometry and other materials.

Materials are references to files, not the file contents. A place can have any
number of representations. This module does not assume a particular VPR method.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .topology import TopologicalMap


class MaterialFormatError(ValueError):
    """Invalid place-material catalog or inconsistent provenance."""


def _relative_file(value: Any, label: str) -> str:
    """Store portable relative paths; never allow absolute/escaping paths."""
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or value.startswith("/")
        or "\\" in value
        or ":" in value.split("/")[0]
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise MaterialFormatError(f"{label}: expected a safe relative file path")
    return value


def _nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise MaterialFormatError(f"{label}: expected a non-empty string")
    return value


@dataclass(frozen=True)
class PlaceMaterial:
    material_id: str
    kind: str
    file_path: str
    place_ids: tuple[str, ...]
    recording_id: str | None = None
    source_material_ids: tuple[str, ...] = ()
    generated_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PlaceMaterialCatalog:
    """A manifest of representations for a particular version of a place map."""

    def __init__(
        self, map_name: str, map_version: str,
        materials: list[PlaceMaterial], known_places: set[str],
    ):
        self.map_name = map_name
        self.map_version = map_version
        self.materials = tuple(materials)
        self.known_places = frozenset(known_places)
        self._by_id = {item.material_id: item for item in self.materials}

    @classmethod
    def from_file(
        cls, path: str | Path, place_map: TopologicalMap, *,
        check_files: bool = False,
    ) -> "PlaceMaterialCatalog":
        manifest = Path(path)
        with manifest.open(encoding="utf-8") as stream:
            document = json.load(stream)
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise MaterialFormatError("expected an object with schema_version = 1")

        name = _nonempty_string(document.get("map_name"), "map_name")
        version = _nonempty_string(document.get("map_version"), "map_version")
        rows = document.get("materials")
        if not isinstance(rows, list):
            raise MaterialFormatError("materials must be an array")

        known_places = set(place_map.nodes)
        materials = []
        used_ids = set()
        for index, row in enumerate(rows):
            label = f"materials[{index}]"
            if not isinstance(row, dict):
                raise MaterialFormatError(f"{label}: expected an object")

            material_id = _nonempty_string(row.get("id"), f"{label}.id")
            if material_id in used_ids:
                raise MaterialFormatError(f"duplicate material id: {material_id}")
            used_ids.add(material_id)
            kind = _nonempty_string(row.get("kind"), f"{label}.kind")
            file_path = _relative_file(row.get("file"), f"{label}.file")

            places = row.get("place_ids")
            if (
                not isinstance(places, list)
                or not places
                or any(not isinstance(place, str) or place not in known_places for place in places)
                or len(places) != len(set(places))
            ):
                raise MaterialFormatError(f"{label}.place_ids: expected unique known places")

            source_ids = row.get("source_material_ids", [])
            if (
                not isinstance(source_ids, list)
                or any(not isinstance(source, str) or not source for source in source_ids)
                or len(source_ids) != len(set(source_ids))
            ):
                raise MaterialFormatError(f"{label}.source_material_ids: invalid IDs")

            recording_id = row.get("recording_id")
            if recording_id is not None:
                recording_id = _nonempty_string(recording_id, f"{label}.recording_id")
            generated_by = row.get("generated_by")
            if generated_by is not None:
                generated_by = _nonempty_string(generated_by, f"{label}.generated_by")
            metadata = row.get("metadata", {})
            if not isinstance(metadata, dict):
                raise MaterialFormatError(f"{label}.metadata: expected an object")
            if check_files and not (manifest.parent / file_path).is_file():
                raise MaterialFormatError(f"{label}: missing file: {file_path}")

            materials.append(PlaceMaterial(
                material_id=material_id, kind=kind, file_path=file_path,
                place_ids=tuple(places), recording_id=recording_id,
                source_material_ids=tuple(source_ids),
                generated_by=generated_by, metadata=metadata,
            ))

        # Check source references and cycles, regardless of row order.
        by_id = {material.material_id: material for material in materials}
        visited: set[str] = set()
        visiting: set[str] = set()

        def visit(material_id: str) -> None:
            if material_id in visiting:
                raise MaterialFormatError(f"cyclic material provenance at {material_id}")
            if material_id in visited:
                return
            visiting.add(material_id)
            for parent in by_id[material_id].source_material_ids:
                if parent not in by_id:
                    raise MaterialFormatError(f"{material_id}: unknown source material {parent}")
                visit(parent)
            visiting.remove(material_id)
            visited.add(material_id)

        for item in materials:
            visit(item.material_id)
        return cls(name, version, materials, known_places)

    def for_place(self, place_id: str, *, kind: str | None = None) -> tuple[PlaceMaterial, ...]:
        if place_id not in self.known_places:
            raise KeyError(f"unknown place: {place_id}")
        return tuple(
            item for item in self.materials
            if place_id in item.place_ids and (kind is None or item.kind == kind)
        )

    def by_id(self, material_id: str) -> PlaceMaterial:
        return self._by_id[material_id]
