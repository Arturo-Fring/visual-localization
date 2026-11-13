"""EXP-011. Знакомство с SALAD: снимок COLD -> эмбеддинг из 8448 чисел.

Запуск: uv run python scripts/exp011_salad_intro.py
Официальная предобученная модель: serizba/salad (DINOv2 ViT-B/14 + SALAD).
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
QUERY_CSV = ROOT / "data/processed/cold_sunny_v1/query.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Как в eval.py авторов: Resize(322, 322), ToTensor, ImageNet Normalize.
# Это растягивает исходные кадры 640x480 — фиксируем это как часть методики.
preprocess = transforms.Compose([
    transforms.Resize((322, 322), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

with QUERY_CSV.open(newline="", encoding="utf-8") as f:
    row = next(csv.DictReader(f))

path = ROOT / row["path"]
with Image.open(path) as photo:
    print("Фотография:", path.name)
    print("Исходный размер (W,H):", photo.size)
    x = preprocess(photo.convert("RGB")).unsqueeze(0).to(DEVICE)

print("Устройство:", DEVICE)
print("Вход (N,C,H,W):", tuple(x.shape))

print("Загружаем предобученную SALAD (ViT-B/14).")
model = torch.hub.load(
    "serizba/salad", "dinov2_salad", trust_repo=True,
).to(DEVICE).eval()

with torch.inference_mode():
    # Backbone возвращает признаки патчей + отдельный глобальный токен.
    patch_features, cls = model.backbone(x)
    # Агрегатор включает Sinkhorn, кластеры и глобальный токен.
    embedding = model.aggregator((patch_features, cls))

print("Карты патч-признаков (N,C,H/14,W/14):", tuple(patch_features.shape))
print("Глобальный токен:", tuple(cls.shape))
print("Дескриптор SALAD:", tuple(embedding.shape))
print("L2-норма дескриптора:", round(float(embedding.norm()), 6))
print("Первые 8 чисел:", [round(float(v), 4) for v in embedding[0, :8]])
