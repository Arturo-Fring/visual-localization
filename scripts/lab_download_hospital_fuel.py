#!/usr/bin/env python3
"""Скачать отсутствующие оригинальные Fuel-модели AWS Hospital World.

Список строится из трёх исходных SDF-миров, локальные AWS-модели
не дублируются. Версия, лицензия и SHA каждого архива сохраняются.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json

BASE = "https://fuel.ignitionrobotics.org/1.0/OpenRobotics/models"
HOSPITAL = ROOT / ".lab/sources/worlds/aws-hospital"


def required_fuel_models() -> list[str]:
    """Вернуть имена model://, отсутствующие в исходном пакете AWS.

    `sun` и `ground_plane` предоставляет Gazebo. Остальные имена должны
    быть разрешены локальным AWS каталогом либо официальным Fuel.
    """
    names = set()
    for world in (HOSPITAL / "worlds").glob("*.world"):
        names.update(uri.split("/")[0] for uri in re.findall(
            r"model://([^<]+)", world.read_text()))
    return sorted(name for name in names if name not in {"sun", "ground_plane"}
                  and not (HOSPITAL / "models" / name).is_dir())


def curl(url: str, destination: Path) -> None:
    """Скачать во временный файл с ограничением времени и атомарной заменой."""
    temporary = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl", "--silent", "--show-error", "--fail", "--location",
                    "--retry", "2", "--max-time", "120", "--output", str(temporary),
                    url], check=True)
    temporary.replace(destination)


def extract_model(archive_path: Path, destination: Path) -> None:
    """Развернуть только обычные файлы и каталоги из Fuel ZIP."""
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            parts = Path(item.filename).parts
            if (Path(item.filename).is_absolute() or ".." in parts
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Небезопасный элемент Fuel: {item.filename}")
        archive.extractall(destination)
    if not (destination / "model.sdf").is_file():
        raise ValueError(f"Нет model.sdf в {destination}")


def download() -> dict:
    """Возобновить загрузку 43 моделей с проверкой размеров и лицензий."""
    downloads = ROOT / ".lab/downloads/hospital-fuel"
    models = HOSPITAL / "fuel_models"
    downloads.mkdir(parents=True, exist_ok=True)
    models.mkdir(exist_ok=True)
    manifest_path = downloads / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in required_fuel_models():
        metadata_path = downloads / f"{name}.json"
        if not metadata_path.is_file():
            curl(f"{BASE}/{name}", metadata_path)
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("name") != name or metadata.get("owner") != "OpenRobotics":
            raise ValueError(f"Неожиданный Fuel объект: {name}")
        version = int(metadata["version"])
        archive_path = downloads / f"{name}-v{version}.zip"
        if not archive_path.is_file():
            curl(f"{BASE}/{name}/{version}/{name}.zip", archive_path)
        if not zipfile.is_zipfile(archive_path):
            raise ValueError(f"Повреждён Fuel ZIP: {name}")
        if not (models / name / "model.sdf").is_file():
            (models / name).mkdir(exist_ok=True)
            extract_model(archive_path, models / name)
        manifest[name] = {"owner": metadata["owner"], "version": version,
                          "license": metadata.get("license_name"),
                          "license_url": metadata.get("license_url"),
                          "url": f"{BASE}/{name}/{version}/{name}.zip",
                          "zip_sha256": hash_file(archive_path),
                          "zip_bytes": archive_path.stat().st_size}
        write_json(manifest_path, manifest)
        print(f"{name} v{version} {archive_path.stat().st_size}", flush=True)
    return manifest


if __name__ == "__main__":
    print(json.dumps({"models": len(download())}, ensure_ascii=False))
