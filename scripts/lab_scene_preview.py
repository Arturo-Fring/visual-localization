#!/usr/bin/env python3
"""Сохранить контактный лист и численную проверку RGB-D съёмки мира."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def summarize_capture(capture: Path, destination: Path) -> dict:
    """Оценить разнообразие RGB и долю конечной глубины для каждого ракурса.

    Одинаковый серый фон и нулевая валидная глубина указывают на ошибку
    загрузки геометрии, хотя ROS/Gazebo могли успешно завершить съёмку.
    """
    observations = json.loads((capture / "observations.json").read_text())
    if not observations:
        raise ValueError("Нет наблюдений")
    rows = []
    frames = []
    for item in observations:
        rgb = np.asarray(Image.open(capture / item["rgb"]).convert("RGB"))
        depth = np.load(capture / item["depth"])
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"Несогласованные размеры RGB-D: {item['id']}")
        valid = np.isfinite(depth) & (depth > 0)
        rows.append({"id": item["id"], "rgb_std": float(rgb.std()),
                     "valid_depth_fraction": float(valid.mean()),
                     "median_valid_depth_m": float(np.median(depth[valid])) if valid.any() else None})
        frames.append(Image.fromarray(rgb))
    width, height = frames[0].size
    columns = min(4, len(frames))
    lines = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, lines * (height + 24)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (frame, row) in enumerate(zip(frames, rows)):
        x = index % columns * width
        y = index // columns * (height + 24)
        sheet.paste(frame, (x, y + 24))
        draw.text((x + 4, y + 4), row["id"], fill="black")
    destination.mkdir(parents=True, exist_ok=True)
    sheet.save(destination / "rgb-contact.png")
    result = {"capture": str(capture.resolve()), "views": rows,
              "all_views_nonblank": all(row["rgb_std"] > 1 and
                                        row["valid_depth_fraction"] > 0.1 for row in rows)}
    (destination / "preview.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Прочитать каталоги съёмки и вывода из командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_capture(args.capture, args.destination), indent=2))


if __name__ == "__main__":
    main()
