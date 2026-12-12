"""Общие адреса, шкалы и конвенция поворота камеры. Без контрольной разметки."""

import os
from pathlib import Path

import numpy as np
from frame import D, H, Map

BASE = Path(".lab/dust2/field")
ROUND = int(os.getenv("FIELD_ROUND", "1"))
SECOND = ROUND == 2
THIRD = ROUND == 3
REPEAT = BASE.with_name("field-second")
EXTENDED = BASE.with_name("field-third")
FINAL = ROUND == 4
ROOT = {1: BASE, 2: REPEAT, 3: EXTENDED, 4: BASE.with_name("field-stream")}[ROUND]
METHODS = (
    ("rotate", "turn_random", "turn_cover", "risk", "guard")
    if ROUND >= 2
    else ("rotate", "random", "cover", "risk")
)
if THIRD:
    METHODS += ("rim", "rim_move")
if FINAL:
    METHODS = ("rotate", "turn_cover")
DIVISORS = (1,) if ROUND >= 3 else (1, 2, 4)
SITES = ("mid", "court", "vault")
P = ROOT / D.name
RINGS = 0 if FINAL else 96
N_DIR = 12
RUNS = 8
N = RINGS * N_DIR + RUNS * 150


def rotations(yaw, pitch):
    """Матрицы камера → локальная карта. Оси камеры вправо, вниз, вперёд."""
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.stack(
        [
            np.c_[s, -c, np.zeros_like(c)],
            np.c_[-c * b, -s * b, -a],
            np.c_[c * a, s * a, -b],
        ],
        axis=-1,
    )


def field_pose():
    m = Map()
    z = np.load(H / "regions.npz")
    t = np.load(H / "terrain.npz")
    area = z["labels"] >= 0
    return m, area, t["floor"]
