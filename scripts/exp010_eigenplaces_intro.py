"""Первое знакомство с EigenPlaces ResNet18: одна фотография -> 512 чисел.

Запуск из корня проекта:
    uv run python scripts/exp010_eigenplaces_intro.py

Первый запуск скачивает официальный код и веса EigenPlaces (а также CosPlace,
который используется авторами при сборке модели).
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Не изменяем пропорции кадра: именно такую обработку использует тест авторов.
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])

# Тот же готовый датасет Sunny: берём первую фотографию из нашего query.csv.
with QUERY_CSV.open(newline="", encoding="utf-8") as f:
    sample = next(csv.DictReader(f))
image_path = ROOT / sample["path"]

with Image.open(image_path) as image:
    image = image.convert("RGB")
    print("Фотография:", image_path.name)
    print("Размер RGB (ширина, высота):", image.size)
    x = preprocess(image).unsqueeze(0).to(DEVICE)

print("Устройство:", DEVICE)
print("Входной тензор (N, C, H, W):", tuple(x.shape))

# Официальная предобученная модель. Первая загрузка требует интернет.
model = torch.hub.load(
    "gmberton/eigenplaces", "get_trained_model",
    backbone="ResNet18", fc_output_dim=512,
    trust_repo=True,
).to(DEVICE).eval()

# ResNet18 создаёт карты признаков, GeM собирает их в вектор, Linear -> 512.
with torch.inference_mode():
    features = model.backbone(x)
    embedding = model.aggregation(features)

print("Карты признаков ResNet18:", tuple(features.shape))
print("Эмбеддинг EigenPlaces:", tuple(embedding.shape))
print("Длина эмбеддинга (L2):", round(torch.linalg.vector_norm(embedding).item(), 6))
print("Первые 8 чисел:", [round(float(v), 4) for v in embedding[0, :8]])
