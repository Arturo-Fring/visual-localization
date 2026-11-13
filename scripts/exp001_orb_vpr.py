#!/usr/bin/env python3
"""EXP-001: ORB image retrieval baseline for a small indoor-place dataset.

Expected dataset (JPG/JPEG/PNG/WEBP):
  data/raw/dataset_v0/reference/<place>/ref1.jpg ... ref3.jpg
  data/raw/dataset_v0/query/<place>/q1.jpg ... q6.jpg

Usage (from the visual-localization repository root):
  uv run --no-sync python scripts/exp001_orb_vpr.py --check-only
  uv run --no-sync python scripts/exp001_orb_vpr.py

Only reads originals. Writes results/exp001_orb_v0/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    raise SystemExit("Нужны OpenCV и NumPy. Проверь: python -c 'import cv2, numpy'")

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class Photo:
    path: Path
    label: str
    gray: np.ndarray
    keypoints: list
    descriptors: np.ndarray | None


def natural_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)$", path.stem)
    return (int(match.group(1)) if match else 999999, path.name.lower())


def list_photos(folder: Path, kind: str) -> list[tuple[Path, str]]:
    if not folder.is_dir():
        raise ValueError(f"Каталог не найден: {folder}")
    collected = []
    expected_prefix = "ref" if kind == "reference" else "q"
    places = sorted(p for p in folder.iterdir() if p.is_dir())
    if not places:
        raise ValueError(f"В {folder} нет папок мест")
    for place in places:
        files = sorted((p for p in place.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED), key=natural_key)
        other = [p.name for p in place.iterdir() if p.is_file() and p.suffix.lower() in {".heic", ".heif"}]
        if other:
            raise ValueError(f"HEIC не читается напрямую: {place / other[0]}. Переведи фото в JPEG.")
        if not files:
            raise ValueError(f"В папке {place} нет фотографий JPG/JPEG/PNG/WEBP")
        for file in files:
            if not re.fullmatch(rf"{expected_prefix}\d+", file.stem, re.IGNORECASE):
                print(f"[Внимание] Название {file.name} нестандартное (ожидается {expected_prefix}1.jpg и т.п.)")
            collected.append((file, place.name))
    return collected


def read_gray(path: Path, max_side: int) -> np.ndarray:
    # imdecode supports paths with Cyrillic characters on all supported OSes.
    data = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Не удалось открыть изображение: {path}")
    height, width = gray.shape
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return gray


def build_photo(path: Path, label: str, detector, max_side: int) -> Photo:
    gray = read_gray(path, max_side)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return Photo(path, label, gray, keypoints, descriptors)


def ratio_matches(q: Photo, ref: Photo, matcher, ratio: float) -> list:
    if q.descriptors is None or ref.descriptors is None or len(ref.descriptors) < 2:
        return []
    knn = matcher.knnMatch(q.descriptors, ref.descriptors, k=2)
    return [m for group in knn if len(group) == 2 for m, n in [group] if m.distance < ratio * n.distance]


def write_csv(path: Path, records: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def save_match_preview(query: Photo, reference: Photo, matches: list, path: Path) -> None:
    matches = sorted(matches, key=lambda m: m.distance)[:35]
    image = cv2.drawMatches(
        query.gray, query.keypoints, reference.gray, reference.keypoints,
        matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if image.shape[1] > 1800:
        ratio = 1800 / image.shape[1]
        image = cv2.resize(image, (1800, round(image.shape[0] * ratio)))
    cv2.imwrite(str(path), image)


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-001: topological localization by ORB + BFMatcher")
    parser.add_argument("--dataset", type=Path, default=Path("data/raw/dataset_v0"))
    parser.add_argument("--output", type=Path, default=Path("results/exp001_orb_v0"))
    parser.add_argument("--max-side", type=int, default=1280, help="Maximum image width/height in pixels")
    parser.add_argument("--nfeatures", type=int, default=1500, help="Maximum ORB keypoints")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio for filtering matches")
    parser.add_argument("--min-matches", type=int, default=1, help="Otherwise return unknown; baseline default=1")
    parser.add_argument("--previews", type=int, default=3, help="Number of match visualization images")
    parser.add_argument("--check-only", action="store_true", help="Only check folders/images; no output files")
    args = parser.parse_args()
    if not (0.05 < args.ratio < 1.0) or args.nfeatures < 1 or args.max_side < 100 or args.min_matches < 1 or args.previews < 0:
        parser.error("Invalid parameters")
    try:
        references = list_photos(args.dataset / "reference", "reference")
        queries = list_photos(args.dataset / "query", "query")
        labels_ref = sorted({label for _, label in references})
        labels_q = sorted({label for _, label in queries})
        if labels_ref != labels_q:
            raise ValueError(f"Названия узлов должны совпадать: reference={labels_ref}, query={labels_q}")
        print("\n=== Dataset v0: проверка ===")
        for label in labels_ref:
            nr = sum(l == label for _, l in references)
            nq = sum(l == label for _, l in queries)
            print(f"{label:20} ref={nr}, query={nq}")
            if nr != 3 or nq != 6:
                print("  [Внимание] Ожидалось 3 reference и 6 query. Это не блокирует эксперимент.")
        print(f"Всего: {len(references)} reference, {len(queries)} query")

        fingerprints: dict[str, Path] = {}
        duplicates = []
        for path, _ in references + queries:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in fingerprints:
                duplicates.append((fingerprints[digest], path))
            else:
                fingerprints[digest] = path
            read_gray(path, args.max_side)  # actual image readability check
        if duplicates:
            print("[Внимание] Найдены побайтово одинаковые фотографии:")
            for first, second in duplicates[:10]:
                print(f"  {first} == {second}")
        if args.check_only:
            print("\nПроверка завершена. Фотографии читаются, выходные файлы не создавались.")
            return 0

        detector = cv2.ORB_create(nfeatures=args.nfeatures)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        ref_photos = [build_photo(path, label, detector, args.max_side) for path, label in references]
        query_photos = [build_photo(path, label, detector, args.max_side) for path, label in queries]
        print(f"\nИспользуем ORB (nfeatures={args.nfeatures}) + BFMatcher(Hamming), ratio={args.ratio}")
        print("Score = число совпадений после ratio-test; класс = класс лучшего эталона.")

        predictions = []
        all_pair_rows = []
        class_rows = []
        previews = []
        for query in query_photos:
            candidates = []
            for ref in ref_photos:
                matches = ratio_matches(query, ref, matcher, args.ratio)
                candidates.append((len(matches), ref, matches))
                all_pair_rows.append({
                    "query": query.path.name,
                    "query_place": query.label,
                    "reference": ref.path.name,
                    "reference_place": ref.label,
                    "matches": len(matches),
                    "query_keypoints": len(query.keypoints),
                    "reference_keypoints": len(ref.keypoints),
                })
            candidates.sort(key=lambda x: (-x[0], x[1].label, x[1].path.name))
            best_score, best_ref, best_matches = candidates[0]
            predicted = best_ref.label if best_score >= args.min_matches else "unknown"
            other_classes = [s for s, ref, _ in candidates if ref.label != predicted]
            runner_up_score = max(other_classes, default=0)
            correct = predicted == query.label
            predictions.append({
                "query": query.path.name,
                "true_place": query.label,
                "predicted_place": predicted,
                "best_reference": f"{best_ref.label}/{best_ref.path.name}",
                "best_matches": best_score,
                "runner_up_class_matches": runner_up_score,
                "margin": best_score - runner_up_score,
                "correct": int(correct),
            })
            scores = {label: max(s for s, ref, _ in candidates if ref.label == label) for label in labels_ref}
            class_rows.append({"query": query.path.name, "true_place": query.label, **scores})
            previews.append((not correct, best_score, query, best_ref, best_matches))
            print(f"{query.label:14}/{query.path.name:12} -> {predicted:14} "
                  f"matches={best_score:3} (next class={runner_up_score:3}) "
                  f"{'OK' if correct else 'ERROR'}")

        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "predictions.csv", predictions, list(predictions[0].keys()))
        write_csv(args.output / "pair_scores.csv", all_pair_rows, list(all_pair_rows[0].keys()))
        write_csv(args.output / "class_scores.csv", class_rows, list(class_rows[0].keys()))

        matrix_labels = labels_ref + ["unknown"]
        confusion = {true: Counter(row["predicted_place"] for row in predictions if row["true_place"] == true)
                     for true in labels_ref}
        write_csv(args.output / "confusion_matrix.csv", [
            {"true_place": label, **{col: confusion[label][col] for col in matrix_labels}}
            for label in labels_ref
        ], ["true_place"] + matrix_labels)

        correct_count = sum(row["correct"] for row in predictions)
        total = len(predictions)
        accuracy = correct_count / total
        metrics = {
            "experiment": "EXP-001", "method": "ORB + BFMatcher(Hamming) + Lowe ratio-test",
            "date_run": datetime.now().astimezone().isoformat(timespec="seconds"),
            "dataset": str(args.dataset), "reference_count": len(references),
            "query_count": total, "classes": labels_ref, "correct": correct_count,
            "top1_accuracy": accuracy,
            "settings": {"orb_nfeatures": args.nfeatures, "ratio": args.ratio,
                         "max_side": args.max_side, "min_matches": args.min_matches},
            "per_class": {label: {"correct": sum(row["correct"] for row in predictions if row["true_place"] == label),
                                   "total": sum(row["true_place"] == label for row in predictions)}
                          for label in labels_ref},
        }
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        previews.sort(key=lambda item: (not item[0], -item[1]))  # errors first
        if args.previews:
            preview_folder = args.output / "previews"
            preview_folder.mkdir(exist_ok=True)
            for i, (_, _, query, best_ref, matches) in enumerate(previews[:args.previews], 1):
                save_match_preview(query, best_ref, matches, preview_folder / f"{i:02}_{query.label}_{query.path.stem}.jpg")

        summary = [
            "# EXP-001 — ORB baseline (Dataset v0)", "",
            f"Запуск: {metrics['date_run']}", "",
            f"Reference: {len(references)} изображений; Query: {total} изображений.", "",
            f"**Top-1 Accuracy: {correct_count}/{total} = {accuracy:.1%}**", "",
            "Метод: ORB → BFMatcher(Hamming) → Lowe ratio-test → эталон с максимальным числом совпадений.", "",
            "## Точность по узлам", "",
        ]
        summary += [f"- `{label}`: {val['correct']}/{val['total']}" for label, val in metrics["per_class"].items()]
        summary += ["", "## Что нужно проанализировать вручную", "",
                    "1. Какие query были перепутаны и какие объекты повторяются в разных узлах?",
                    "2. Отличаются ли позиции reference и query достаточно сильно?",
                    "3. Есть ли кадры с малым количеством ключевых точек / почти нулевым score?",
                    "4. Что изменится при геометрической проверке (RANSAC)?", "",
                    "ВНИМАНИЕ: три узла в одной комнате — это предварительный тест распознавания известных видов, а не проверка метрической позы (x,y,θ).", ""]
        (args.output / "report.md").write_text("\n".join(summary), encoding="utf-8")
        print(f"\n=== ИТОГ: {correct_count}/{total} = {accuracy:.1%} (Top-1 Accuracy) ===")
        print(f"Результаты: {args.output.resolve()}")
        print("Файлы: predictions.csv, pair_scores.csv, class_scores.csv, confusion_matrix.csv, metrics.json, report.md")
        return 0
    except (OSError, ValueError, cv2.error) as exc:
        print(f"\n[Ошибка] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
