"""EXP-009: расширяем Cloudy Reference 35 -> 70 -> 140 -> 280.

Запуск из корня проекта:
    uv run python scripts/prepare_exp009_cold.py

База из 35 изображений (EXP-005/007) сохраняется БЕЗ ИЗМЕНЕНИЙ.
Новые эталоны берём только из Cloudy, используя положение камеры для
разнообразия ракурсов. Sunny здесь не читается и не участвует в отборе.
"""

import csv
import math
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/cold/seq3_cloudy1.tar"
BASE_CSV = ROOT / "data/processed/cold_cloudy_v1/reference.csv"
OUT = ROOT / "data/processed/cold_cloudy_exp009"
BUDGETS = (35, 70, 140, 280)
ANGLE_WEIGHT_M = 0.75  # эвристика: 1 рад разницы поворота ~ 0.75 м в метрике отбора


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_pose(filename):
    """Имя кадра COLD: t<timestamp>_x<X>_y<Y>_a<theta>.jpeg."""
    t, x, y, a = Path(filename).stem.split("_")
    return float(t[1:]), float(x[1:]), float(y[1:]), float(a[1:])


def pose_distance(a, b):
    """Метрика разнообразия: расстояние XY + отличие угла обзора.

    Это НЕ ошибка локализации, а критерий подбора эталонов.
    """
    dtheta = math.atan2(math.sin(a["angle"] - b["angle"]),
                        math.cos(a["angle"] - b["angle"]))
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2
                     + (ANGLE_WEIGHT_M * dtheta) ** 2)


def farthest_add(selected, candidates, count):
    """Жадно добавляем кадры, наиболее отличные от уже выбранных.

    На каждом шаге для кандидата смотрим расстояние до БЛИЖАЙШЕГО
    выбранного эталона и берём тот, у кого оно максимальное.
    """
    remaining = [row for row in candidates
                 if row["filename"] not in {r["filename"] for r in selected}]
    for _ in range(count):
        if not remaining:
            raise RuntimeError("В Cloudy не хватает различных изображений")
        chosen = max(remaining, key=lambda c: min(pose_distance(c, r) for r in selected))
        selected.append(chosen)
        remaining.remove(chosen)


def main():
    base = read_csv(BASE_CSV)  # 35 оригинальных эталонов В ИСХОДНОМ ПОРЯДКЕ
    if len(base) != BUDGETS[0]:
        raise RuntimeError(f"Ожидалось 35 исходных эталонов, найдено {len(base)}")
    if len({r["filename"] for r in base}) != len(base):
        raise RuntimeError("В исходной базе есть повторяющиеся фотографии")
    for row in base:
        # DictReader возвращает строки — для сравнения поз переводим их в float.
        for field in ("time", "x", "y", "angle"):
            row[field] = float(row[field])
        if not (ROOT / row["path"]).is_file():
            raise FileNotFoundError(ROOT / row["path"])

    # 1. Читаем имена и разметку ВСЕХ Cloudy-кадров, не извлекая JPEG.
    with tarfile.open(ARCHIVE) as archive:
        member = archive.extractfile("seq3_cloudy1/localization/places.lst")
        if member is None:
            raise RuntimeError("В архиве отсутствует places.lst")
        lines = member.read().decode("utf-8").splitlines()
        available = set(archive.getnames())
        frames = []
        for line in lines:
            filename, place = line.split()
            if f"seq3_cloudy1/std_cam/{filename}" not in available:
                continue
            t, x, y, angle = parse_pose(filename)
            frames.append({"filename": filename, "place": place,
                           "time": t, "x": x, "y": y, "angle": angle})

        frames.sort(key=lambda row: row["time"])  # порядок TAR произвольный
        places = sorted({r["place"] for r in base})
        available_places = {r["place"] for r in frames}
        if set(places) != available_places:
            raise RuntimeError(f"Метки Cloudy: {available_places}, исходные: {places}")

        base_counts = Counter(r["place"] for r in base)
        reference = list(base)
        print("Исходная база:", len(reference), dict(sorted(base_counts.items())))

        # 2. Строим строго вложенные базы. При каждом удвоении удваиваем
        #    количество эталонов КАЖДОГО помещения, сохраняя старые кадры.
        for budget in BUDGETS[1:]:
            for place in places:
                selected = [r for r in reference if r["place"] == place]
                target = base_counts[place] * budget // BUDGETS[0]
                candidates = [r for r in frames if r["place"] == place]
                farthest_add(selected, candidates, target - len(selected))
                already = {r["filename"] for r in reference}
                reference.extend(r for r in selected if r["filename"] not in already)
            if len(reference) != budget:
                raise RuntimeError(f"Ожидалось {budget} эталонов, получено {len(reference)}")
            print(f"{budget} эталонов:",
                  dict(sorted(Counter(r["place"] for r in reference).items())))

        # 3. Копируем ТОЛЬКО новые 245 JPEG. Первые 35 остаются на прежних путях.
        OUT.mkdir(parents=True, exist_ok=True)
        for row in reference[BUDGETS[0]:]:
            path = Path("data/processed/cold_cloudy_exp009/extra") / row["place"] / row["filename"]
            target = ROOT / path
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(f"seq3_cloudy1/std_cam/{row['filename']}")
            if source is None:
                raise FileNotFoundError(row["filename"])
            with source, target.open("wb") as dest:
                dest.write(source.read())
            row["path"] = str(path)

    # Сохраняем основной CSV: первые 35 строк — оригинальная база EXP-007.
    # Для бюджета N берём первые N строк: reference[:N].
    with (OUT / "reference.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("path", "filename", "place", "time", "x", "y", "angle"))
        writer.writeheader()
        writer.writerows(reference)

    print("\nГотово. Reference:", OUT / "reference.csv")
    print("Sunny Query НЕ изменяется: data/processed/cold_sunny_v1/query.csv")
    print("Для 35/70/140/280 эталонов используем первые N строк reference.csv.")


if __name__ == "__main__":
    main()
