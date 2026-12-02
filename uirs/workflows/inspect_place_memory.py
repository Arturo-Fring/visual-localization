"""Первый исполняемый Workflow просмотра карты с разными материалами и записи."""
from __future__ import annotations

from pathlib import Path

from ..methods.material_coverage import material_coverage
from ..place_materials import PlaceMaterialCatalog
from ..recordings import RecordingManifest
from ..topology import TopologicalMap


def inspect_place_memory(
    map_file: str | Path, material_file: str | Path, *,
    recording_file: str | Path | None = None,
    check_files: bool = False,
) -> dict:
    place_map = TopologicalMap.from_file(map_file)
    catalog = PlaceMaterialCatalog.from_file(material_file, place_map, check_files=check_files)
    report = {
        "map": {
            "name": catalog.map_name,
            "version": catalog.map_version,
            "places": len(place_map.nodes),
            "physical_connections": len(place_map.edges),
        },
        "total_materials": len(catalog.materials),
        "representation_coverage": material_coverage(catalog),
    }
    if recording_file is not None:
        recording = RecordingManifest.from_file(recording_file, check_files=check_files)
        report["recording"] = {
            "id": recording.recording_id,
            "source": recording.source,
            "time_domain": recording.time_domain,
            "sensor_streams": [stream.name for stream in recording.sensor_streams],
            "evaluation_only": [stream.name for stream in recording.evaluation_streams],
        }
    return report
