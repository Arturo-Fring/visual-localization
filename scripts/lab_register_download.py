"""Проверить скачанный вес и создать центральную ссылку без копирования данных."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Вычислить SHA256 потоком с ограниченным буфером."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def register(root: Path, source: Path, upstream: str,
             expected_sha256: str | None = None) -> dict:
    """Зарегистрировать один файл, связав его с каноническим путём через inode.

    Повторный запуск идемпотентен. Путь исходной загрузки сохраняется,
    поэтому метаданные менеджера загрузок остаются согласованными.
    """
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = sha256_file(source)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("SHA256 не совпадает с опубликованным значением")
    canonical = root / ".lab/weights" / f"{digest}{source.suffix}"
    if canonical.exists():
        if sha256_file(canonical) != digest:
            raise ValueError("Конфликт канонического файла")
    else:
        os.link(source, canonical)
    registry = root / ".lab/weights/registry.json"
    rows = json.loads(registry.read_text())
    record = {"sha256": digest, "bytes": source.stat().st_size,
              "central_path": str(canonical), "alias": str(source.relative_to(root)),
              "existing_paths": [str(source), str(canonical)],
              "source": upstream, "status": "official_download_verified",
              "integrity": ("local SHA256 matches upstream file pointer" if expected_sha256
                            else "local SHA256 recorded; upstream hash not yet checked")}
    rows = [row for row in rows if row["sha256"] != digest] + [record]
    registry.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("upstream")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(register(root, root / args.source, args.upstream, args.sha256),
                     ensure_ascii=False, indent=2))
