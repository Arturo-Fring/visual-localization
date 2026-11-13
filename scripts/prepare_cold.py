"""EXP-005: готовим Cloudy 1 из COLD без распаковки всего TAR-архива.

Запуск из корня проекта:
    uv run python scripts/prepare_cold.py

Reference и Query взяты из ОДНОГО прохода. Это учебный baseline, а не
независимое тестирование на новом маршруте. Позже проверим Cloudy -> Sunny.
"""

import csv
import math
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/cold/seq3_cloudy1.tar"
OUT = ROOT / "data/processed/cold_cloudy_v1"

# Эталон примерно каждые 6 секунд отдельно для каждого помещения.
# Запросы — не ближе 1.5 с к любому эталону, с шагом >= 1 с.
REFERENCE_STEP_S = 6.0
QUERY_STEP_S = 1.0
TIME_GAP_S = 1.5

# Не используем в запросах ракурсы, практически совпадающие с эталонными:
# считаем их близкими, если расстояние < 0.35 м И поворот < 20 градусов.
DISTANCE_GAP_M = 0.35
ANGLE_GAP_RAD = math.radians(20)


def pose_from_filename(filename):
    """t..._x..._y..._a....jpeg -> (время, x, y, угол в радианах)."""
    parts = Path(filename).stem.split("_")
    return (float(parts[0][1:]), float(parts[1][1:]),
            float(parts[2][1:]), float(parts[3][1:]))


def angle_distance(a, b):
    """Минимальная разница двух углов с учётом перехода -pi <-> pi."""
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def too_similar_position(q, r):
    distance = math.hypot(q["x"] - r["x"], q["y"] - r["y"])
    turn = angle_distance(q["angle"], r["angle"])
    return distance < DISTANCE_GAP_M and turn < ANGLE_GAP_RAD


with tarfile.open(ARCHIVE, "r") as tar:
    # places.lst: <имя JPEG> <метка места>. Координаты есть в самом имени.
    member = tar.getmember("seq3_cloudy1/localization/places.lst")
    with tar.extractfile(member) as file:
        lines = file.read().decode("utf-8").splitlines()

    available = set(tar.getnames())
    frames = []
    for line in lines:
        filename, place = line.split()
        archive_path = f"seq3_cloudy1/std_cam/{filename}"
        if archive_path not in available:
            continue  # Разметка могла содержать кадры другой камеры.
        t, x, y, angle = pose_from_filename(filename)
        frames.append({"filename": filename, "place": place,
                       "time": t, "x": x, "y": y, "angle": angle})

    frames.sort(key=lambda row: row["time"])  # В TAR порядок произвольный!
    places = sorted({row["place"] for row in frames})
    print("Изображений по помещениям:", dict(sorted(Counter(r["place"] for r in frames).items())))

    # 1. Отбираем эталоны, распределённые по времени в каждом помещении.
    references = []
    last_ref_time = {place: float("-inf") for place in places}
    for frame in frames:
        place = frame["place"]
        if frame["time"] - last_ref_time[place] >= REFERENCE_STEP_S:
            references.append(frame)
            last_ref_time[place] = frame["time"]

    # 2. Выбираем другие кадры в Query. Исключаем кадры прямо возле эталонов
    # по времени И повторения почти той же позы даже позднее в маршруте.
    queries = []
    last_query_time = float("-inf")
    ref_names = {row["filename"] for row in references}
    for frame in frames:
        if frame["filename"] in ref_names:
            continue
        if frame["time"] - last_query_time < QUERY_STEP_S:
            continue
        if any(abs(frame["time"] - ref["time"]) < TIME_GAP_S
               or too_similar_position(frame, ref) for ref in references):
            continue
        queries.append(frame)
        last_query_time = frame["time"]

    print("Эталоны:", dict(sorted(Counter(r["place"] for r in references).items())))
    print("Запросы: ", dict(sorted(Counter(r["place"] for r in queries).items())))
    if set(r["place"] for r in queries) != set(places):
        raise RuntimeError("Не все помещения представлены в Query. "
                           "Попробуй увеличить REFERENCE_STEP_S до 8.0.")

    # 3. Извлекаем только выбранные фотографии и пишем метаданные в CSV.
    # Имя файла оставляем исходным, чтобы не терять информацию о позе.
    OUT.mkdir(parents=True, exist_ok=True)
    for split, rows in (("reference", references), ("query", queries)):
        for row in rows:
            relative_path = Path("data/processed/cold_cloudy_v1") / split / row["place"] / row["filename"]
            dest = ROOT / relative_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(f"seq3_cloudy1/std_cam/{row['filename']}")
            with source, dest.open("wb") as target:
                target.write(source.read())
            row["path"] = str(relative_path)

        with (OUT / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("path", "filename", "place", "time", "x", "y", "angle"))
            writer.writeheader()
            writer.writerows(rows)

print(f"\nГотово: {len(references)} эталонов, {len(queries)} запросов")
print(f"Папка: {OUT}")
print("Это один проход: результаты нельзя считать проверкой на независимой съёмке.")
