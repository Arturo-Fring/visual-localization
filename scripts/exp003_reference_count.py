"""EXP-003: сколько эталонных фото нужно для одного места?

Запускать из корня visual-localization:
    uv run python scripts/exp003_reference_count.py

Используем уже вычисленные ORB-совпадения из EXP-001.
Никакой повторной обработки изображений нет.
"""

import csv
from itertools import combinations, product
from pathlib import Path

PLACES = ("cabinet", "desk_a", "desk_b")
REFS = ("ref1.jpg", "ref2.jpg", "ref3.jpg")
SOURCE = Path("results/exp001_orb_v0/pair_scores.csv")
OUTPUT = Path("results/exp003_reference_count/experiments.csv")


# Считываем оценки: сколько ORB-совпадений у каждой пары Query–Reference.
# Ключ словаря = (истинное место query, файл query, место эталона, файл эталона).
with SOURCE.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

scores = {}
for row in rows:
    key = (row["query_place"], row["query"], row["reference_place"], row["reference"])
    scores[key] = int(row["matches"])

# q1.jpg встречается во всех трёх местах — поэтому в ключе нужен и true_place.
queries = sorted({(row["query_place"], row["query"]) for row in rows})
results = []

for n_refs in (1, 2, 3):
    # Пример для n_refs=2: (ref1,ref2), (ref1,ref3), (ref2,ref3).
    choices = list(combinations(REFS, n_refs))

    # Перебираем все наборы эталонов для трёх мест независимо.
    for selection in product(choices, repeat=len(PLACES)):
        correct = 0

        for true_place, query_name in queries:
            place_scores = {}

            for place, chosen_refs in zip(PLACES, selection):
                # Как в EXP-001: класс оцениваем по лучшему его эталону.
                place_scores[place] = max(
                    scores[(true_place, query_name, place, ref)]
                    for ref in chosen_refs
                )

            # Порядок PLACES определяет выбор при одинаковых оценках.
            predicted = max(PLACES, key=lambda place: place_scores[place])
            correct += predicted == true_place

        results.append({
            "n_refs": n_refs,
            **{place: "+".join(ref.removesuffix(".jpg") for ref in chosen)
               for place, chosen in zip(PLACES, selection)},
            "correct": correct,
            "total": len(queries),
            "accuracy": round(100 * correct / len(queries), 2),
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nЭталонов | Комбинаций | Мин. точность | Средняя | Макс.")
for n_refs in (1, 2, 3):
    group = [row for row in results if row["n_refs"] == n_refs]
    accuracies = [row["accuracy"] for row in group]
    print(f"{n_refs:^8} | {len(group):^10} | {min(accuracies):>11.1f}% |"
          f" {sum(accuracies) / len(accuracies):>6.1f}% | {max(accuracies):>5.1f}%")

print(f"\nВсего проверено: {len(results)} конфигураций")
print(f"Детальные результаты: {OUTPUT}")
print("Средняя точность — по конфигурациям эталонов, не по новым изображениям.")
