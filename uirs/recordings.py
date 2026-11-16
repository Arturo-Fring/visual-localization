"""Metadata for recorded, independently timestamped sensor streams.

An evaluation-only stream (ground truth) is deliberately not an observation
stream. Actual decoding, timestamp synchronization and rosbag import come later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .place_materials import MaterialFormatError, _nonempty_string, _relative_file


@dataclass(frozen=True)
class RecordedStream:
    name: str
    kind: str
    file_path: str
    frame_id: str | None


@dataclass(frozen=True)
class RecordingManifest:
    recording_id: str
    source: str
    time_domain: str
    sensor_streams: tuple[RecordedStream, ...]
    evaluation_streams: tuple[RecordedStream, ...]
    camera_setup: dict

    @classmethod
    def from_file(
        cls, path: str | Path, *, check_files: bool = False,
    ) -> "RecordingManifest":
        manifest = Path(path)
        with manifest.open(encoding="utf-8") as stream:
            document = json.load(stream)
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise MaterialFormatError("recording: expected schema_version = 1")

        used_names: set[str] = set()

        def read_streams(field: str) -> tuple[RecordedStream, ...]:
            rows = document.get(field, [])
            if not isinstance(rows, list):
                raise MaterialFormatError(f"{field} must be an array")
            streams = []
            for index, item in enumerate(rows):
                label = f"{field}[{index}]"
                if not isinstance(item, dict):
                    raise MaterialFormatError(f"{label}: expected an object")
                name = _nonempty_string(item.get("name"), f"{label}.name")
                if name in used_names:
                    raise MaterialFormatError(f"duplicate stream name: {name}")
                used_names.add(name)
                kind = _nonempty_string(item.get("kind"), f"{label}.kind")
                if field == "streams" and kind.lower() in {"ground_truth", "ground_truth_pose", "true_pose"}:
                    raise MaterialFormatError(f"{label}: ground truth must be evaluation_only")
                file_path = _relative_file(item.get("file"), f"{label}.file")
                frame_id = item.get("frame_id")
                if frame_id is not None:
                    frame_id = _nonempty_string(frame_id, f"{label}.frame_id")
                if check_files and not (manifest.parent / file_path).is_file():
                    raise MaterialFormatError(f"{label}: missing file: {file_path}")
                streams.append(RecordedStream(name, kind, file_path, frame_id))
            return tuple(streams)

        data_streams = read_streams("streams")
        truth_streams = read_streams("evaluation_only")
        camera_setup = document.get("camera_setup", {})
        if not isinstance(camera_setup, dict):
            raise MaterialFormatError("camera_setup must be an object")

        return cls(
            recording_id=_nonempty_string(document.get("recording_id"), "recording_id"),
            source=_nonempty_string(document.get("source"), "source"),
            time_domain=_nonempty_string(document.get("time_domain"), "time_domain"),
            sensor_streams=data_streams,
            evaluation_streams=truth_streams,
            camera_setup=camera_setup,
        )
