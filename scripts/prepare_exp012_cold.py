"""EXP-012: все размеченные std_cam-кадры seq3_sunny1 без разреживания.

Запуск: python scripts/prepare_exp012_cold.py
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUNNY = ROOT / "data/raw/sunny/seq3_sunny1"
LABELS = SUNNY / "localization/places.lst"
REF_CSV = ROOT / "data/processed/cold_cloudy_exp009/reference.csv"
OLD_QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
OUT = ROOT / "data/processed/cold_sunny_full/query.csv"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_pose(filename):
    """Формат COLD: t<time>_x<x>_y<y>_a<angle>.jpeg."""
    t, x, y, a = Path(filename).stem.split("_")
    return float(t[1:]), float(x[1:]), float(y[1:]), float(a[1:])


def prepare():
    references = read_csv(REF_CSV)[:140]
    if len(references) != 140:
        raise ValueError("Не найдено 140 эталонов EXP-009")
    places = {r["place"] for r in references}
    images_dir = SUNNY / "std_cam"
    if not LABELS.is_file() or not images_dir.is_dir():
        raise FileNotFoundError(f"Требуется распакованная Sunny: {SUNNY}")

    frames, missed, excluded, seen = [], 0, Counter(), set()
    for line_no, line in enumerate(LABELS.read_text(encoding="utf-8").splitlines(), 1):
        tokens = line.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        if len(tokens) != 2:
            raise ValueError(f"Неожиданная строка places.lst:{line_no}: {line}")
        filename, place = tokens
        if place not in places:
            excluded[place] += 1
            continue
        image = images_dir / filename
        if not image.is_file():
            missed += 1
            continue
        if filename in seen:
            raise ValueError(f"Дублирован кадр: {filename}")
        seen.add(filename)
        t, x, y, angle = parse_pose(filename)
        frames.append({
            "path": str(image.relative_to(ROOT)),
            "filename": filename, "place": place,
            "time": t, "x": x, "y": y, "angle": angle,
        })

    frames.sort(key=lambda r: (r["time"], r["filename"]))
    if not frames or {r["place"] for r in frames} != places:
        raise ValueError("Не удалось получить кадры всех четырёх помещений")
    if missed:
        raise FileNotFoundError(f"В std_cam отсутствует {missed} размеченных файлов; эксперимент не полный")
    if OLD_QUERY_CSV.is_file():
        old = {r["filename"] for r in read_csv(OLD_QUERY_CSV)}
        current = {r["filename"] for r in frames}
        if not old.issubset(current):
            raise ValueError(f"Не найдены {len(old - current)} кадра из прежней 80-query выборки")
        print(f"Проверка: все {len(old)} прежних Query присутствуют в новом списке")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("path", "filename", "place", "time", "x", "y", "angle"))
        writer.writeheader()
        writer.writerows(frames)

    print("Sunny std_cam — полная размеченная последовательность:", len(frames))
    print("По помещениям:", dict(sorted(Counter(r["place"] for r in frames).items())))
    print("Исключённые классы (без эталонов):", dict(excluded))
    print("Интервал времени:", round(frames[-1]["time"] - frames[0]["time"], 2), "с")
    print("Сохранено:", OUT)
    print("Изображения не дублируются; исходная 80-query CSV не изменена.")
    if len(frames) != 753:
        print(f"ВНИМАНИЕ: ожидали примерно 753 кадра, получили {len(frames)}; проверь исходный архив.")
    return frames


if __name__ == "__main__":
    prepare()
