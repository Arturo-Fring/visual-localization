#!/usr/bin/env python3
"""Разрешить ошибочные относительные пути DAE к оригинальным фотографиям AWS."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / ".lab/sources/worlds"


def link_photos() -> dict:
    """Создать одну ссылку на исходные фото вне Git-репозитория Hospital.

    DAE ищут `../../../../photos` от каталога `models/<name>/meshes`,
    то есть в соседнем с `aws-hospital` каталоге. В исходном репозитории
    фотографии находятся в `aws-hospital/photos`; их байты не меняются.
    """
    source = WORLDS / "aws-hospital/photos"
    target = WORLDS / "photos"
    names = ("PortraitA_01.jpg", "PortraitD_01.jpg", "PortraitD_02.jpg",
             "PortraitE_01.jpg", "PortraitE_02.jpg")
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError("Ссылка photos указывает на другой источник")
    elif target.exists():
        raise FileExistsError(target)
    else:
        target.symlink_to(source, target_is_directory=True)
    result = {"link": str(target), "source": str(source), "original_photos": list(names)}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    link_photos()
