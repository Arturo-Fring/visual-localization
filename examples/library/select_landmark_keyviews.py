#!/usr/bin/env python3
"""Выбрать Keyviews по сохранённым ID 3D-ориентиров, без PyCOLMAP/GPU.

Запуск: python3 examples/library/select_landmark_keyviews.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from uirs.research.keyviews import greedy_landmark_cover, landmark_coverage


def main() -> None:
    """Показать выбор и долю ориентиров для бюджета восемь кадров."""
    source = ROOT / "docs/lab_evidence/2026-12-02/landmark-keyviews/landmark-tracks.json"
    tracks = json.loads(source.read_text())["tracks_by_view"]
    reference = {name: points for name, points in tracks.items()
                 if not name.endswith("_c3")}
    chosen = greedy_landmark_cover(reference, budget=8)
    print(json.dumps({"selected": chosen,
                      "fraction_landmarks": landmark_coverage(reference, chosen)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
