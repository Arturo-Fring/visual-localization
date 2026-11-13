"""EXP-002: сравнение ORB и ORB + RANSAC на Dataset v0.

Запуск из корня проекта:
    python scripts/exp002_orb_ransac.py
"""

import csv
from pathlib import Path

import cv2
import numpy as np


DATASET = Path("data/raw/dataset_v0")
OUTPUT = Path("results/exp002_orb_ransac")
PLACES = ("cabinet", "desk_a", "desk_b")

orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def get_features(path):
    """Вернуть ключевые точки (с координатами) и ORB-дескрипторы."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    height, width = image.shape
    if max(height, width) > 1280:
        scale = 1280 / max(height, width)
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return orb.detectAndCompute(image, None)


def compare(query, reference):
    """Вернуть (число совпадений после ratio test, число RANSAC-inliers)."""
    q_points, q_desc = query
    r_points, r_desc = reference
    if q_desc is None or r_desc is None or len(r_desc) < 2:
        return 0, 0

    # Для каждого дескриптора query ищем два ближайших в reference.
    pairs = matcher.knnMatch(q_desc, r_desc, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good.append(first)

    # Для гомографии нужны хотя бы четыре пары соответствующих точек.
    if len(good) < 4:
        return len(good), 0

    # DMatch хранит индексы: queryIdx и trainIdx.
    src = np.float32([q_points[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([r_points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    inliers = int(mask.sum()) if H is not None and mask is not None else 0
    return len(good), inliers


# 1. Извлекаем признаки девяти эталонных фотографий только один раз.
references = {}
for place in PLACES:
    references[place] = []
    for i in range(1, 4):
        path = DATASET / "reference" / place / f"ref{i}.jpg"
        references[place].append(get_features(path))

# 2. Для каждого query сравниваем оба способа оценки сходства.
rows = []
orb_correct = 0
ransac_correct = 0

for true_place in PLACES:
    for i in range(1, 7):
        filename = f"q{i}.jpg"
        path = DATASET / "query" / true_place / filename
        query = get_features(path)

        orb_scores = {}
        ransac_scores = {}
        for place in PLACES:
            comparisons = [compare(query, ref) for ref in references[place]]
            orb_scores[place] = max(good for good, _ in comparisons)
            ransac_scores[place] = max(inliers for _, inliers in comparisons)

        orb_place = max(orb_scores, key=orb_scores.get)
        ransac_place = max(ransac_scores, key=ransac_scores.get)
        if max(orb_scores.values()) == 0:
            orb_place = "unknown"
        if max(ransac_scores.values()) == 0:
            ransac_place = "unknown"

        orb_ok = orb_place == true_place
        ransac_ok = ransac_place == true_place
        orb_correct += orb_ok
        ransac_correct += ransac_ok

        print(
            f"{true_place:8}/{filename:6} | "
            f"ORB: {orb_place:8} | RANSAC: {ransac_place:8} | "
            f"inliers={ransac_scores}"
        )

        rows.append([
            true_place, filename, orb_place, ransac_place,
            int(orb_ok), int(ransac_ok),
            *[orb_scores[place] for place in PLACES],
            *[ransac_scores[place] for place in PLACES],
        ])

# 3. Печатаем итог и записываем единственный CSV-файл.
count = len(rows)
print(f"\nORB:          {orb_correct}/{count} = {orb_correct / count:.1%}")
print(f"ORB + RANSAC: {ransac_correct}/{count} = {ransac_correct / count:.1%}")

OUTPUT.mkdir(parents=True, exist_ok=True)
with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "true_place", "query", "orb_pred", "ransac_pred", "orb_ok", "ransac_ok",
        *[f"orb_{place}" for place in PLACES],
        *[f"ransac_{place}" for place in PLACES],
    ])
    writer.writerows(rows)
print(f"Таблица: {OUTPUT / 'comparison.csv'}")
