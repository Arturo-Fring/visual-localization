#!/usr/bin/env python3
"""Сформировать непротекающие RGB-индексы независимых сессий Bookstore."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uirs.research.lab import hash_file


def index_splits(reference: Path, query: Path, dataset: Path,
                 evaluation: Path) -> dict:
    """Вынести метки мест за пределы входов RGB-кодировщика.

    ID `reference_000`/`query_000` не содержат названия места.
    Query-файлы не используются при формировании эталонов или графа.
    Метки и соответствие исходным ID лежат только в evaluation-каталоге.
    """
    labels = {}
    checksums = {}
    split_rows = {}
    for role, capture in (("reference", reference), ("query", query)):
        observations = json.loads((capture / "observations.json").read_text())
        rows = []
        for index, item in enumerate(observations):
            identifier = f"{role}_{index:03d}"
            path = (capture / item["rgb"]).resolve()
            digest = item["sha256"][path.name]
            if hash_file(path) != digest:
                raise ValueError(f"Изображение повреждено: {path}")
            source_id = item["id"].removeprefix("query_")
            if "_yaw" not in source_id:
                raise ValueError(f"Нет заранее заданной метки: {source_id}")
            place = source_id.split("_yaw", 1)[0]
            labels[identifier] = {"place": place, "source_id": item["id"],
                                  "capture": str(capture.resolve())}
            rows.append({"id": identifier, "rgb": str(path), "rgb_sha256": digest})
            checksums.setdefault(role, set()).add(digest)
        split_rows[role] = rows
    overlap = checksums["reference"] & checksums["query"]
    if overlap:
        raise ValueError(f"Побайтовые дубликаты между сессиями: {len(overlap)}")
    dataset.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    for role, rows in split_rows.items():
        (dataset / f"{role}.json").write_text(json.dumps({"frames": rows}, indent=2) + "\n")
    (evaluation / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    result = {"reference_count": len(checksums["reference"]),
              "query_count": len(checksums["query"]),
              "cross_split_duplicate_hashes": 0,
              "evaluation_labels": str((evaluation / "labels.json").resolve())}
    (evaluation / "index-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Создать RGB-индексы и отдельные оценочные метки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("query", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    print(json.dumps(index_splits(args.reference, args.query,
                                  args.dataset, args.evaluation), indent=2))


if __name__ == "__main__":
    main()
