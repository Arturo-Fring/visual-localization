"""EXP-004: распознавание трёх известных мест с помощью DINOv2 (CLS + cosine)."""

import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# Папки считаем относительно проекта, а не текущей директории терминала.
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/raw/dataset_v0"
OUTPUT = ROOT / "results/exp004_dinov2_v0"
PLACES = ("cabinet", "desk_a", "desk_b")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Предобученная DINOv2 ViT-S/14. Веса не обучаем, только получаем признаки.
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
model = model.to(DEVICE).eval()

# Как в вводном скрипте: RGB -> 518x518 -> тензор -> нормализация.
# ВНИМАНИЕ: Resize((518, 518)) искажает пропорции вертикальных фото.
# Для первого baseline оставляем одинаковую обработку всех снимков.
preprocess = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])


@torch.inference_mode()
def get_embedding(path):
    """Фотография -> тензор размера (384,) с единичной длиной."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        x = preprocess(image).unsqueeze(0).to(DEVICE)  # (1, 3, 518, 518)

    features = model.forward_features(x)
    cls = features["x_norm_clstoken"]             # (1, 384), torch.Tensor
    cls = F.normalize(cls, p=2, dim=1)             # длина вектора = 1
    return cls[0]                                  # (384,)


# 1. Один раз вычисляем эмбеддинги всех девяти эталонов.
references = {}
for place in PLACES:
    references[place] = []
    for number in range(1, 4):
        path = DATASET / "reference" / place / f"ref{number}.jpg"
        embedding = get_embedding(path)
        references[place].append((path.name, embedding))


# 2. Для каждого запроса ищем самый похожий эталон каждого места.
rows = []
correct = 0

for true_place in PLACES:
    for number in range(1, 7):
        filename = f"q{number}.jpg"
        path = DATASET / "query" / true_place / filename
        query_embedding = get_embedding(path)

        scores = {}          # Лучшее косинусное сходство для каждого места.
        best_refs = {}       # Имя эталона, давшего лучший результат.

        for place in PLACES:
            candidates = []
            for ref_name, ref_embedding in references[place]:
                # Векторы единичной длины: скалярное произведение = cosine similarity.
                similarity = torch.dot(query_embedding, ref_embedding).item()
                candidates.append((similarity, ref_name))

            scores[place], best_refs[place] = max(candidates)

        # Как в ORB: место определяется по лучшему из его трёх эталонов.
        prediction = max(scores, key=scores.get)
        success = prediction == true_place
        correct += success

        print(f"{true_place:7}/{filename:6} -> {prediction:7} "
              f"similarity={scores[prediction]:.3f} "
              f"ref={best_refs[prediction]} "
              f"{'OK' if success else 'ERROR'}")

        rows.append({
            "query": f"{true_place}/{filename}",
            "true_place": true_place,
            "prediction": prediction,
            "best_reference": best_refs[prediction],
            "cabinet": round(scores["cabinet"], 5),
            "desk_a": round(scores["desk_a"], 5),
            "desk_b": round(scores["desk_b"], 5),
            "correct": success,
        })


# 3. Сохраняем результаты, как в EXP-001.
accuracy = correct / len(rows) * 100
print(f"\nDINOv2 CLS: {correct}/{len(rows)} = {accuracy:.1f}% (Top-1 Accuracy)")

OUTPUT.mkdir(parents=True, exist_ok=True)
output_file = OUTPUT / "predictions.csv"
with output_file.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Результаты: {output_file}")
