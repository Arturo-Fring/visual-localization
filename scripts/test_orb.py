import cv2
import numpy as np
from pathlib import Path

# Создаём тестовое изображение
image = np.zeros((500, 500), dtype=np.uint8)

# Добавляем геометрические фигуры
cv2.rectangle(image, (50, 50), (200, 200), 255, 3)
cv2.circle(image, (350, 150), 70, 255, 3)
cv2.line(image, (100, 350), (400, 350), 255, 4)
cv2.putText(
    image,
    "VPR",
    (170, 270),
    cv2.FONT_HERSHEY_SIMPLEX,
    2,
    255,
    3,
)

# Создаём детектор ORB
orb = cv2.ORB_create(nfeatures=500)

# Находим ключевые точки и дескрипторы
keypoints, descriptors = orb.detectAndCompute(image, None)

print(f"Найдено ключевых точек: {len(keypoints)}")

if descriptors is not None:
    print(f"Размер массива дескрипторов: {descriptors.shape}")
    print(f"Тип дескрипторов: {descriptors.dtype}")

# Отображаем ключевые точки на изображении
result = cv2.drawKeypoints(
    image,
    keypoints,
    None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
)

# Сохраняем результат
output_path = Path("results/figures/orb_test.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output_path), result)

print(f"Результат сохранён: {output_path}")
