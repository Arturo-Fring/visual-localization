"""Проверка опоры и маршрута для двух профилей. Переиспользует редактор STUDIO."""

import sys

from navigation import build, prepare, read
from sensors import B

for key in sys.argv[1:]:
    site = "office" if key == "joint-office" else "apartment_0"
    prepare(key, B / site, 8 if site == "office" else 4)
    _, cfg, _ = read(key, "base")
    build(key, {**cfg["parameters"], "side": 0.7}, ends=cfg["ends"], name="wide")
