"""Проверка кэша по содержимому. Старый файл без подписи требует пересчёта."""

import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(files, *settings):
    """Порядок входов важен, особенно при перенумерации эталонов."""
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in files:
        h.update(bytes.fromhex(digest(path)))
    return h.hexdigest()


class Artifact:
    def __init__(self, path, key):
        self.path = path
        self.key = key
        self.stamp = path.with_name(path.name + ".sha256")

    def current(self):
        if not self.path.is_file() or not self.stamp.is_file():
            return False
        return self.stamp.read_text().split() == [self.key, digest(self.path)]

    def commit(self):
        # Подпись появляется только после удачной записи результата.
        self.stamp.write_text(f"{self.key} {digest(self.path)}\n")


def numbered(folder, count, extension="png"):
    """Запретить пропуски и остатки предыдущей, более длинной серии."""
    paths = sorted(folder.glob(f"*.{extension}"))
    if (
        not count
        or len(paths) != count
        or any(p.name != f"{i:05}.{extension}" for i, p in enumerate(paths))
    ):
        raise ValueError(
            f"{folder} — ожидается {count} файлов подряд с номера 00000, получено {len(paths)}"
        )
    return paths
