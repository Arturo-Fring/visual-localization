"""EXP-005: DINOv2 CLS + cosine на COLD Cloudy (4 помещения).

Сначала запустить scripts/prepare_cold.py, затем:
    uv run python scripts/exp005_cold_dinov2.py
"""

import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/cold_cloudy_v1"
OUT = ROOT / "results/exp005_cold_cloudy"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


references = read_csv(DATA / "reference.csv")
queries = read_csv(DATA / "query.csv")
places = sorted({row["place"] for row in references})
assert places == sorted({row["place"] for row in queries}), "Метки Reference и Query различаются"

# Те же входные преобразования, что в EXP-004.
# Resize((518, 518)) искажает пропорции — позже сравним с другими вариантами.
preprocess = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])

print("Загружаем DINOv2 ViT-S/14. Устройство:", DEVICE)
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
model = model.to(DEVICE).eval()


@torch.inference_mode()
def embedding(row):
    """JPEG -> нормализованный CLS-вектор размера (384,)."""
    with Image.open(ROOT / row["path"]) as image:
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    cls = model.forward_features(x)["x_norm_clstoken"]  # (1, 384)
    return F.normalize(cls, dim=1)[0]                   # (384,)


def encode(rows, title):
    vectors = []
    for i, row in enumerate(rows, 1):
        vectors.append(embedding(row))
        if i % 20 == 0 or i == len(rows):
            print(f"{title}: {i}/{len(rows)}")
    return torch.stack(vectors)                          # (N, 384)


ref_vectors = encode(references, "Reference")
query_vectors = encode(queries, "Query")

# Сохраняем эмбеддинги, чтобы позже исследовать количество эталонов
# без повторного запуска тяжёлой нейросети.
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "embeddings.npz",
                    reference=ref_vectors.cpu().numpy(),
                    query=query_vectors.cpu().numpy())

# Так как все CLS-векторы нормализованы, скалярное произведение = cosine.
# (кол-во запросов, 384) @ (384, кол-во эталонов)
# -> матрица (кол-во запросов, кол-во эталонов).
similarities = (query_vectors @ ref_vectors.T).cpu().numpy()

predictions = []
confusion = {real: {pred: 0 for pred in places} for real in places}

for i, query in enumerate(queries):
    # Для каждого места берём сходство с его лучшим эталоном.
    best_per_place = {}
    for place in places:
        indexes = [j for j, ref in enumerate(references) if ref["place"] == place]
        j = max(indexes, key=lambda idx: similarities[i, idx])
        best_per_place[place] = (float(similarities[i, j]), j)

    predicted = max(places, key=lambda place: best_per_place[place][0])
    similarity, best_idx = best_per_place[predicted]
    ref = references[best_idx]
    confusion[query["place"]][predicted] += 1

    # Не метрическая поза камеры, а ошибка позы НАЙДЕННОГО ЭТАЛОНА.
    xy_error = math.hypot(float(query["x"]) - float(ref["x"]),
                          float(query["y"]) - float(ref["y"]))
    angle_diff = float(query["angle"]) - float(ref["angle"])
    angle_error = abs(math.degrees(math.atan2(math.sin(angle_diff), math.cos(angle_diff))))

    sorted_scores = sorted((item[0] for item in best_per_place.values()), reverse=True)
    predictions.append({
        "query": query["filename"], "true_place": query["place"],
        "predicted": predicted, "reference": ref["filename"],
        "correct": int(predicted == query["place"]),
        "cosine": round(similarity, 5),
        "margin_top2": round(sorted_scores[0] - sorted_scores[1], 5),
        "xy_error_m": round(xy_error, 4),
        "angle_error_deg": round(angle_error, 2),
        **{f"score_{place}": round(best_per_place[place][0], 5) for place in places},
    })

# Accuracy: доля запросов с правильным помещением.
accuracy = sum(row["correct"] for row in predictions) / len(predictions)

# Macro-F1: F1 по каждому помещению, затем обычное среднее (без весов).
class_metrics = []
for place in places:
    tp = confusion[place][place]
    fp = sum(confusion[real][place] for real in places if real != place)
    fn = sum(confusion[place][pred] for pred in places if pred != place)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_metrics.append({"place": place, "support": tp + fn,
                          "precision": round(precision, 4),
                          "recall": round(recall, 4), "f1": round(f1, 4)})
macro_f1 = sum(row["f1"] for row in class_metrics) / len(class_metrics)

# Таблица ошибок: строки = реальные помещения, столбцы = предсказанные.
print("\nМатрица ошибок (строки=истина, столбцы=предсказание):")
print(f"{'':8}" + " ".join(f"{place:>7}" for place in places))
for real in places:
    print(f"{real:8}" + " ".join(f"{confusion[real][pred]:7d}" for pred in places))

print(f"\nTop-1 Accuracy: {accuracy:.1%} ({sum(r['correct'] for r in predictions)}/{len(predictions)})")
print(f"Macro-F1:       {macro_f1:.3f}")
print(f"Median XY error of retrieved reference: {np.median([r['xy_error_m'] for r in predictions]):.2f} м")
print("\nПо помещениям:")
for row in class_metrics:
    print(f"  {row['place']:6}  n={row['support']:3}  precision={row['precision']:.3f} "
          f"recall={row['recall']:.3f} F1={row['f1']:.3f}")


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


write_csv("predictions.csv", predictions)
write_csv("class_metrics.csv", class_metrics)
write_csv("confusion.csv", [{"true_place": real, **confusion[real]} for real in places])
print("\nФайлы результатов:", OUT)
