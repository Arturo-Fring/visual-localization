"""Именованные экспериментальные модели. Уклон в градусах, длины в метрах."""

import json
from pathlib import Path

DATA = json.loads(Path(__file__).with_suffix(".json").read_text())
CELL = DATA["cell_m"]
CAMERA = DATA["camera_m"]


def profile(name, variant="base"):
    values = DATA["profiles"][name].copy()
    if variant != "base":
        values.update(DATA["variants"][name][variant])
    return values


def height_status(z, floor, known, *, camera=CAMERA, tolerance=0.25):
    """На неизвестном этаже нет оснований для жёсткого запрета."""
    if not known:
        return "unknown"
    return "height" if abs(z - floor - camera) > tolerance else "ok"
