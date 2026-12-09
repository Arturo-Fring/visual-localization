#!/usr/bin/env python3
"""Составить воспроизводимый каталог оригинальных Gazebo сцен и ресурсов."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json
from uirs.research.scene_catalog import audit_clearpath_geometry, audit_sdf_assets


def catalog() -> dict:
    """Зафиксировать SHA источника, исходную лицензию и статический аудит.

    `asset_audit` не доказывает визуальное качество, физическую
    проходимость или запуск Gazebo. Эти проверки имеют отдельные статусы.
    """
    config = json.loads((ROOT / "configs/scenes/realistic-worlds.json").read_text())
    validation_file = ROOT / "docs/lab_evidence/2026-12-10/scenes/validation.json"
    validation = (json.loads(validation_file.read_text())["results"]
                  if validation_file.is_file() else {})
    source_base = ROOT / ".lab/sources/worlds"
    rows = []
    for spec in config["scenes"]:
        source = source_base / spec["source"]
        world = source / spec["world"]
        if not world.is_file():
            raise FileNotFoundError(world)
        roots = [source / name for name in spec["model_roots"]]
        if spec["kind"] == "urdf_spawn":
            audit = audit_clearpath_geometry(source, source / spec["geometry"])
        else:
            audit = audit_sdf_assets(world, roots)
        revision = (subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                            text=True).strip() if (source / ".git").exists()
                    else None)
        measured = validation.get(spec["id"], {})
        rows.append({**spec, "source_root": str(source), "world_sha256": hash_file(world),
                     "source_revision": revision, "model_paths": [str(path) for path in roots],
                     "asset_audit": audit,
                     "gazebo_sdf_status": measured.get("gazebo11", "not_checked"),
                     "camera_status": measured.get("camera", "not_checked"),
                     "robot_status": measured.get("robot", "not_checked")})
    result = {"schema_version": 1, "scenes": rows,
              "scope": "local source and direct model URI audit; no inferred traversability"}
    destination = ROOT / "docs/lab_evidence/2026-12-10/scenes"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "catalog.json", result)
    return result


if __name__ == "__main__":
    for scene in catalog()["scenes"]:
        audit = scene["asset_audit"]
        print(scene["id"], audit["mesh_files"], audit["texture_files"],
              len(audit.get("missing_model_or_asset_uris", audit.get("missing_package_meshes", []))))
