"""EXP-002: сравнение ORB и ORB + RANSAC на трёх местах Dataset v0.

Запуск из корня visual-localization:
    uv run scripts/exp002_orb_ransac.py

Выход: results/exp002_orb_ransac/comparison.csv и images/*.jpg
"""

import csv
from pathlib import Path

import cv2
import numpy as np


# 1. Настройки: изображения уже разложены по известным папкам.
DATASET = Path("data/raw/dataset_v0")
OUTPUT = Path("results/exp002_orb_ransac")
PLACES = ("cabinet", "desk_a", "desk_b")

# ORB — объект детектора/описателя признаков.
# Он ищет ключевые точки (в т. ч. с помощью FAST), определяет их ориентацию
# и строит для каждой бинарный дескриптор из 256 бит = 32 байта.
orb = cv2.ORB_create(nfeatures=1500)

# BFMatcher — объект полного перебора дескрипторов.
# NORM_HAMMING: расстояние = число различающихся битов двух ORB-дескрипторов.
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def get_features(path):
    """Вернуть (изображение, keypoints, descriptors) для одной фотографии."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    # Уменьшаем большие фото: быстрее ORB и одинаково с EXP-001.
    height, width = image.shape
    if max(height, width) > 1280:
        scale = 1280 / max(height, width)
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)

    keypoints, descriptors = orb.detectAndCompute(image, None)
    # image: numpy-массив яркостей пикселей, форма (высота, ширина).
    # keypoints: список объектов cv2.KeyPoint; keypoints[i].pt = (x, y).
    # descriptors: numpy-массив uint8 формы (число_точек, 32).
    # Дескриптор №i описывает ключевую точку №i; если точек нет — None.
    return image, keypoints, descriptors


def compare(query, reference):
    """Вернуть (good_matches, mask), где mask показывает RANSAC-inliers."""
    _, q_points, q_desc = query
    _, r_points, r_desc = reference

    if q_desc is None or r_desc is None or len(r_desc) < 2:
        return [], None

    # Для КАЖДОГО дескриптора query перебираем ВСЕ дескрипторы reference.
    # k=2: оставляем два ближайших кандидата (с минимальным Hamming distance).
    # pairs: список пар объектов cv2.DMatch, по одной паре на query-дескриптор.
    pairs = matcher.knnMatch(q_desc, r_desc, k=2)

    good = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        first, second = pair  # Два лучших соответствия ОДНОЙ query-точки.

        # Lowe's ratio test: лучший кандидат должен быть заметно ближе второго.
        # 0.75 — доля (75%), НЕ 0.75%. Меньшее расстояние означает больше сходства.
        if first.distance < 0.75 * second.distance:
            good.append(first)
            # first: cv2.DMatch
            # first.queryIdx — номер дескриптора/точки в QUERY;
            # first.trainIdx — номер дескриптора/точки в REFERENCE;
            # first.distance — вычисленное расстояние Хэмминга.

    # Гомографию нельзя определить по менее чем четырём парам точек.
    if len(good) < 4:
        return good, None

    # Дескрипторы позволили найти пары; теперь используем КООРДИНАТЫ точек.
    src = np.float32([q_points[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([r_points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # RANSAC подбирает гомографию H (матрицу 3×3) по случайным четвёркам
    # соответствий и отмечает точки, согласующиеся с лучшей моделью.
    # 3.0 — максимальная ошибка перепроецирования в ПИКСЕЛЯХ,
    # а не величина смещения точек между двумя фотографиями.
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    # mask: numpy-массив формы (len(good), 1): 1 = inlier, 0 = outlier.
    # Порядок значений mask совпадает с порядком элементов good.
    return good, mask if H is not None else None


def inlier_count(mask):
    """Сколько совпадений RANSAC считает согласованными?"""
    return int(mask.sum()) if mask is not None else 0


def save_matches(query, reference, good, mask, path, title):
    """Сохранить две фотографии рядом: зелёные inliers, красные outliers."""
    q_img, q_points, _ = query
    r_img, r_points, _ = reference
    q_h, q_w = q_img.shape
    r_h, r_w = r_img.shape

    # Холст для двух серых изображений (BGR нужен для цветных линий).
    canvas = np.full((max(q_h, r_h) + 55, q_w + r_w, 3), 245, np.uint8)
    canvas[55:55 + q_h, :q_w] = cv2.cvtColor(q_img, cv2.COLOR_GRAY2BGR)
    canvas[55:55 + r_h, q_w:q_w + r_w] = cv2.cvtColor(r_img, cv2.COLOR_GRAY2BGR)

    flags = mask.ravel().tolist() if mask is not None else [0] * len(good)
    inliers = [m for m, ok in zip(good, flags) if ok]
    outliers = [m for m, ok in zip(good, flags) if not ok]

    # Чтобы линии не закрывали весь кадр, рисуем до 40 каждого вида.
    # При этом счётчики в заголовке — полные, без ограничения.
    for matches, color in ((outliers[:40], (40, 40, 230)),
                           (inliers[:40], (50, 190, 50))):
        for m in matches:
            x1, y1 = q_points[m.queryIdx].pt
            x2, y2 = r_points[m.trainIdx].pt
            p1 = (round(x1), round(y1) + 55)
            p2 = (round(x2) + q_w, round(y2) + 55)
            cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)

    caption = f"{title} | good={len(good)} | inliers={len(inliers)}"
    cv2.putText(canvas, caption, (12, 33), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


# 2. Эталонные признаки считаем ОДИН РАЗ для девяти фотографий.
# references["cabinet"][0] = (image, keypoints, descriptors) для ref1.jpg.
references = {}
for place in PLACES:
    references[place] = [
        get_features(DATASET / "reference" / place / f"ref{i}.jpg")
        for i in range(1, 4)
    ]

OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "images").mkdir(exist_ok=True)
rows = []
orb_correct = 0
ransac_correct = 0

# 3. Для каждого запроса сравниваем 9 пар изображений.
for true_place in PLACES:
    for i in range(1, 7):
        filename = f"q{i}.jpg"
        query = get_features(DATASET / "query" / true_place / filename)

        # Для каждого места получаем три результата, по одному на эталон.
        comparisons = {
            place: [compare(query, ref) for ref in references[place]]
            for place in PLACES
        }

        # Как в EXP-001: максимум числа good matches среди трёх эталонов.
        orb_scores = {
            place: max(len(good) for good, mask in comparisons[place])
            for place in PLACES
        }
        # EXP-002: максимум числа inliers среди трёх эталонов.
        ransac_scores = {
            place: max(inlier_count(mask) for good, mask in comparisons[place])
            for place in PLACES
        }

        orb_place = max(orb_scores, key=orb_scores.get)
        ransac_place = max(ransac_scores, key=ransac_scores.get)
        if orb_scores[orb_place] == 0:
            orb_place = "unknown"
        if ransac_scores[ransac_place] == 0:
            ransac_place = "unknown"

        orb_correct += orb_place == true_place
        ransac_correct += ransac_place == true_place
        print(f"{true_place:8}/{filename:6} | ORB: {orb_place:8} | "
              f"RANSAC: {ransac_place:8} | inliers={ransac_scores}")

        rows.append([
            true_place, filename, orb_place, ransac_place,
            int(orb_place == true_place), int(ransac_place == true_place),
            *[orb_scores[place] for place in PLACES],
            *[ransac_scores[place] for place in PLACES],
        ])

        # 4. Сохраняем результат геометрической проверки с лучшим эталоном.
        # Если место определено неверно, дополнительно рисуем правильное место:
        # так можно сравнить, что именно перепутала система.
        places_to_draw = [ransac_place]
        if ransac_place != true_place:
            places_to_draw.append(true_place)

        for place in places_to_draw:
            if place == "unknown":
                continue
            best_ref = max(range(3), key=lambda j: inlier_count(comparisons[place][j][1]))
            good, mask = comparisons[place][best_ref]
            name = f"{true_place}_{filename[:-4]}_{place}_ref{best_ref + 1}.jpg"
            save_matches(query, references[place][best_ref], good, mask,
                         OUTPUT / "images" / name,
                         f"QUERY: {true_place}/{filename}  REF: {place}/ref{best_ref + 1}")

# 5. Итоговые результаты — как в прежнем скрипте.
count = len(rows)
print(f"\nORB:          {orb_correct}/{count} = {orb_correct / count:.1%}")
print(f"ORB + RANSAC: {ransac_correct}/{count} = {ransac_correct / count:.1%}")

with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "true_place", "query", "orb_pred", "ransac_pred", "orb_ok", "ransac_ok",
        *[f"orb_{place}" for place in PLACES],
        *[f"ransac_{place}" for place in PLACES],
    ])
    writer.writerows(rows)

print(f"Таблица: {OUTPUT / 'comparison.csv'}")
print(f"Визуализации: {OUTPUT / 'images'}")
