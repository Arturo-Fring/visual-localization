#!/usr/bin/env python3
"""Скачать исходные категории 3DGEMS с проверкой архивов и SHA256.

Архивы и распакованные модели остаются в игнорируемом `.lab`.
Скрипт не меняет системные каталоги Gazebo и не публикует сторонние меши.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file, write_json

BASE = "https://data.nvision2.eecs.yorku.ca/3DGEMS/data"
CATEGORIES = ("worlds", "decoration", "earthquake", "electronics", "food",
              "furniture", "kitchen", "miscellaneous", "shapes", "stationery", "tools")


def checked_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """Отклонить абсолютные пути, переходы наверх и специальные файлы."""
    members = archive.getmembers()
    for member in members:
        parts = Path(member.name).parts
        if (Path(member.name).is_absolute() or ".." in parts
                or not (member.isfile() or member.isdir())):
            raise ValueError(f"Небезопасный элемент архива: {member.name}")
    return members


def download() -> dict:
    """Возобновить готовые архивы и развернуть оригинальные ресурсы локально."""
    downloads = ROOT / ".lab/downloads/3dgems"
    destination = ROOT / ".lab/sources/worlds/3dgems"
    downloads.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in CATEGORIES:
        archive_path = downloads / f"{name}.tar.gz"
        if not archive_path.is_file():
            temporary = archive_path.with_suffix(".part")
            subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                            "--continue-at", "-", "--output", str(temporary),
                            f"{BASE}/{name}.tar.gz"], check=True)
            temporary.replace(archive_path)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = checked_members(archive)
            archive.extractall(destination, members=members, filter="data")
        manifest[name] = {"url": f"{BASE}/{name}.tar.gz",
                          "sha256": hash_file(archive_path),
                          "archive_bytes": archive_path.stat().st_size,
                          "members": len(members)}
        print(name, manifest[name]["archive_bytes"], flush=True)
        write_json(downloads / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(download(), ensure_ascii=False, indent=2))
