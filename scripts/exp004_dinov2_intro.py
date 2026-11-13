"""EXP-004, шаг 1: одна фотография -> признаки DINOv2 (ViT-S/14).

Запуск из корня проекта:
    uv run python scripts/exp004_dinov2_intro.py

При первом запуске torch.hub скачает официальный код и веса модели.
"""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Фотография, на которой ORB ранее ошибся.
IMAGE_PATH = Path("data/raw/dataset_v0/query/desk_b/q6.jpg")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Превращаем фотографию в тензор для нейросети.
# 518 = 37 * 14: изображение разобьётся на сетку 37 x 37 патчей.
# Для первого опыта используем простое масштабирование до квадрата.
# Позже проверим подготовку без искажения пропорций.
preprocess = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

image = Image.open(IMAGE_PATH).convert("RGB")  # Объект PIL.Image
x = preprocess(image).unsqueeze(0).to(DEVICE)  # torch.Tensor [1, 3, 518, 518]

# 2. Загружаем предобученный Vision Transformer.
# torch.hub получает код и веса из официального репозитория Meta.
model = torch.hub.load(
    "facebookresearch/dinov2", "dinov2_vits14", trust_repo=True
)
model = model.to(DEVICE).eval()  # Работа на GPU/CPU, режим инференса

# 3. Извлекаем признаки. Мы НЕ обучаем нейросеть (градиенты отключены).
with torch.inference_mode():
    output = model.forward_features(x)  # Словарь с тензорами признаков

cls = output["x_norm_clstoken"]      # [1, 384]: глобальный признак изображения
patches = output["x_norm_patchtokens"]  # [1, 1369, 384]: признаки патчей

print("Устройство:", DEVICE)
print("Исходное изображение (W x H):", image.size)
print("Входной тензор:", tuple(x.shape))
print("Количество патчей:", patches.shape[1], "(37 x 37)")
print("Признаки патчей:", tuple(patches.shape))
print("Глобальный CLS-признак:", tuple(cls.shape))
print("Первые 8 значений CLS:", cls[0, :8].cpu().tolist())
