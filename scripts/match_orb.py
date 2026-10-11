import cv2
import numpy as np
from pathlib import Path

# Пути к изображениям
reference_path = Path("data/reference/P01/ref.jpg")

query_paths = {
    "same": Path("data/query_evening/P01/same.jpg"),
    "different": Path("data/query_evening/P02/diff.jpg"),
    "same_near": Path("data/query_evening/P01/same_near.jpg"),

}

# Создаём ORB
orb = cv2.ORB_create(nfeatures=1000)

# Создаём сопоставитель дескрипторов
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Не удалось открыть {path}")

    # Уменьшаем большие фотографии с телефона
    h, w = image.shape
    scale = min(1.0, 1000 / max(h, w))

    if scale < 1.0:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

    return image


# Обрабатываем эталон
reference = load_image(reference_path)

kp_ref, des_ref = orb.detectAndCompute(reference, None)

print(f"Reference: {len(kp_ref)} ключевых точек")

if des_ref is None:
    raise RuntimeError("На эталонном изображении нет дескрипторов")

# Сравниваем с каждым query
for name, path in query_paths.items():

    query = load_image(path)

    kp_query, des_query = orb.detectAndCompute(query, None)

    if des_query is None:
        print(f"{name}: дескрипторы не найдены")
        continue

    # Находим по два ближайших дескриптора
    pairs = matcher.knnMatch(des_query, des_ref, k=2)

    # Lowe ratio test
    good_matches = []

    for pair in pairs:
        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    good_matches.sort(key=lambda m: m.distance)
    # Геометрическая проверка с помощью RANSAC
    inlier_matches = []

    if len(good_matches) >= 4:

        pts_query = np.float32([
            kp_query[m.queryIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        pts_ref = np.float32([
            kp_ref[m.trainIdx].pt
            for m in good_matches
        ]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            pts_query,
            pts_ref,
            cv2.RANSAC,
            4.0
        )

        if H is not None and mask is not None:
            inlier_matches = [
                m for m, flag in zip(good_matches, mask.ravel())
                if flag
            ]
    print(f"\nQuery: {name}")
    print(f"Ключевых точек: {len(kp_query)}")
    print(f"Хороших совпадений: {len(good_matches)}")
    print(f"Хороших совпадений: {len(good_matches)}")
    print(f"RANSAC inliers: {len(inlier_matches)}")
    # Визуализация
    result = cv2.drawMatches(
        query,
        kp_query,
        reference,
        kp_ref,
        inlier_matches[:40],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    output = Path(f"results/figures/ransac_{name}.jpg")

    output.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output), result)

    print(f"Сохранено: {output}")
