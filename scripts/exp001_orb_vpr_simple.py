"""EXP-001: определение одного из трёх мест по фотографии с помощью ORB.

Запуск из корня проекта: python scripts/exp001_orb_vpr_simple.py
"""

import csv
from pathlib import Path

import cv2


# 1. Настройки эксперимента
DATASET = Path("data/raw/dataset_v0")
OUTPUT = Path("results/exp001_orb_simple")
PLACES = ("cabinet", "desk_a", "desk_b")

orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def get_descriptors(path):
    """Прочитать фото и вычислить его ORB-дескрипторы."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    # Как в предыдущем скрипте: уменьшаем большие изображения до 1280 px.
    height, width = image.shape
    if max(height, width) > 1280:
        scale = 1280 / max(height, width)
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )

    keypoints, descriptors = orb.detectAndCompute(image, None)
    return descriptors


def count_matches(query, reference):
    """Посчитать совпадения, прошедшие Lowe's ratio test."""
    if query is None or reference is None or len(reference) < 2:
        return 0

    pairs = matcher.knnMatch(query, reference, k=2)
    good = 0
    for pair in pairs:
        if len(pair) == 2:
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good += 1
    return good


# 2. Один раз вычисляем признаки девяти эталонных фотографий
references = {}
for place in PLACES:
    references[place] = []
    for i in range(1, 4):
        path = DATASET / "reference" / place / f"ref{i}.jpg"
        references[place].append(get_descriptors(path))


# 3. Для каждой query-фотографии находим наиболее похожее место
rows = []
correct = 0

for true_place in PLACES:
    for i in range(1, 7):
        filename = f"q{i}.jpg"
        query_path = DATASET / "query" / true_place / filename
        query = get_descriptors(query_path)

        scores = {}
        for place in PLACES:
            # Из трёх эталонов этого места берём лучший результат.
            scores[place] = max(
                count_matches(query, ref) for ref in references[place]
            )

        best_place = max(scores, key=scores.get)
        prediction = best_place if scores[best_place] > 0 else "unknown"
        is_correct = prediction == true_place
        correct += is_correct

        print(f"{true_place}/{filename} -> {prediction} | {scores} | "
              f"{'OK' if is_correct else 'ERROR'}")

        rows.append([filename, true_place, prediction, int(is_correct),
                     *[scores[place] for place in PLACES]])


# 4. Считаем общую точность и сохраняем одну таблицу
accuracy = correct / len(rows)
print(f"\nTop-1 Accuracy: {correct}/{len(rows)} = {accuracy:.1%}")

OUTPUT.mkdir(parents=True, exist_ok=True)
with (OUTPUT / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["query", "true_place", "predicted_place", "correct", *PLACES])
    writer.writerows(rows)

print(f"Таблица результатов: {OUTPUT / 'predictions.csv'}")
