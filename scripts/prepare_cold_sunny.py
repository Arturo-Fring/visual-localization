"""EXP-007: готовим независимые Query из COLD Sunny 1.

Reference НЕ меняем: используем 35 изображений из Cloudy (EXP-005/006).
Изображения Sunny уже распакованы; заново копировать JPEG не нужно.

Запуск из корня visual-localization:
    uv run python scripts/prepare_cold_sunny.py
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUNNY = ROOT / "data/raw/sunny/seq3_sunny1"
CLOUDY_CSV = ROOT / "data/processed/cold_cloudy_v1/reference.csv"
OUT = ROOT / "data/processed/cold_sunny_v1"
QUERY_STEP_S = 2.0  # берём приблизительно один кадр каждые 2 секунды на место


def parse_pose(filename):
    """Из t..._x..._y..._a....jpeg извлекаем время и оценённую позу."""
    t, x, y, a = Path(filename).stem.split("_")
    return float(t[1:]), float(x[1:]), float(y[1:]), float(a[1:])


# Проверяем, что используем прежнюю базу эталонов, а не новую выборку.
with CLOUDY_CSV.open(newline="", encoding="utf-8") as f:
    references = list(csv.DictReader(f))
reference_places = {row["place"] for row in references}

# В places.lst содержатся кадры и метки помещений. Нам нужны только
# кадры обычной камеры std_cam (omni_cam НЕ используем).
frames = []
with (SUNNY / "localization/places.lst").open(encoding="utf-8") as f:
    for line in f:
        filename, place = line.split()
        image = SUNNY / "std_cam" / filename
        if not image.is_file():
            continue
        if place not in reference_places:
            continue  # у такого места нет эталонов Cloudy, оценить его нельзя

        t, x, y, angle = parse_pose(filename)
        frames.append({
            "path": str(image.relative_to(ROOT)),
            "filename": filename,
            "place": place,
            "time": t,
            "x": x,
            "y": y,
            "angle": angle,
        })

frames.sort(key=lambda row: row["time"])  # порядок файлов произвольный
if not frames:
    raise RuntimeError("Не найдены JPEG в data/raw/sunny/seq3_sunny1/std_cam/")

# Выбираем разреженный набор запросов с детерминированным шагом во времени.
# ВАЖНО: Sunny — другой проход, поэтому исключать Query рядом с Reference
# по времени нельзя. Временные метки у разных проходов не сопоставимы.
queries = []
last_time = {place: float("-inf") for place in reference_places}
for frame in frames:
    place = frame["place"]
    if frame["time"] - last_time[place] >= QUERY_STEP_S:
        queries.append(frame)
        last_time[place] = frame["time"]

query_places = {row["place"] for row in queries}
if query_places != reference_places:
    raise RuntimeError(f"Не совпадают классы Cloudy={reference_places}, Sunny={query_places}")

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "query.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=("path", "filename", "place", "time", "x", "y", "angle"))
    writer.writeheader()
    writer.writerows(queries)

print("Cloudy Reference:", len(references), dict(sorted(Counter(r["place"] for r in references).items())))
print("Sunny (все std_cam):", len(frames), dict(sorted(Counter(r["place"] for r in frames).items())))
print("Sunny Query:", len(queries), dict(sorted(Counter(r["place"] for r in queries).items())))
print("Список запросов:", OUT / "query.csv")
print("JPEG не копировались: CSV ссылается на исходные файлы Sunny.")
