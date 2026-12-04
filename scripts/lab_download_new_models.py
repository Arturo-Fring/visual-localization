"""Последовательно скачать и проверить большие веса из открытого реестра."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lab_register_download import register, sha256_file
from uirs.research.resources import require_memory_headroom


def status(config: dict) -> list[dict]:
    """Показать файлы без чтения многогигабайтных payload в RAM."""
    rows = []
    for model in config["models"]:
        directory = ROOT / ".lab/downloads" / model["id"]
        path = directory / model["weight"]
        partial_bytes = (sum(item.stat().st_size for item in directory.rglob("*.incomplete"))
                         if directory.exists() else 0)
        rows.append({"id": model["id"], "exists": path.exists(),
                     "bytes_on_disk": path.stat().st_size if path.exists() else 0,
                     "partial_bytes": partial_bytes,
                     "expected_bytes": model["bytes"]})
    return rows


def run(config: dict) -> None:
    """Возобновить загрузку по одной модели и зарегистрировать SHA256."""
    for model in config["models"]:
        require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
        free = shutil.disk_usage(ROOT).free
        if free - model["bytes"] < config["system_reserve_bytes"]:
            raise RuntimeError("Недостаточно места с учётом резерва системы")
        directory = ROOT / ".lab/downloads" / model["id"]
        path = directory / model["weight"]
        if not (path.exists() and path.stat().st_size == model["bytes"]
                and sha256_file(path) == model["sha256"]):
            command = ["hf", "download", model["repo"], *model["files"],
                       "--local-dir", str(directory), "--max-workers", "1"]
            print(f"Загрузка {model['id']}: {' '.join(command)}", flush=True)
            for attempt in range(1, 6):
                result = subprocess.run(command, check=False,
                                        env={**os.environ, "HF_HUB_DISABLE_XET": "1"})
                if result.returncode == 0:
                    break
                if attempt == 5:
                    raise RuntimeError(f"Не удалось загрузить {model['id']} за пять попыток")
                delay_s = min(20 * attempt, 60)
                print(f"Повтор {model['id']} через {delay_s} с после кода {result.returncode}",
                      flush=True)
                time.sleep(delay_s)
        if path.stat().st_size != model["bytes"]:
            raise ValueError(f"Неверный размер: {model['id']}")
        register(ROOT, path, f"https://huggingface.co/{model['repo']}", model["sha256"])
        print(f"Проверено: {model['id']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true", help="Только показать состояние")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/lab/new-model-downloads.json").read_text())
    if args.status:
        print(json.dumps(status(config), ensure_ascii=False, indent=2))
    else:
        run(config)
