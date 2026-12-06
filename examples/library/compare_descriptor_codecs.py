"""Сравнить размер карты и query-качество FP16, INT8 и reference-only PCA."""

from pathlib import Path
import json
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uirs.research.descriptor_codecs import DescriptorCodec, fit_codec

KINDS = ("fp32", "fp16", "int8", "pca32", "pca64", "pca128")


def load_split(model: str, split: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Проверить синхронность дескрипторов, ID и независимой разметки."""
    features = ROOT / ".lab/features/house-sequences-v1" / model
    data = ROOT / ".lab/datasets/house-sequences-v1/evaluation"
    vectors = np.load(features / f"{split}.npy")
    ids = json.loads((features / f"{split}.json").read_text())["ids"]
    labels = json.loads((data / f"{split}.json").read_text())["labels"]
    if ids != [row["id"] for row in labels] or len(vectors) != len(ids):
        raise ValueError(f"Несогласованные данные {model}/{split}")
    return vectors, ids, [row["place"] for row in labels]


def top_place(query: np.ndarray, reference: np.ndarray,
              labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть cosine ближайшего эталона и его место для каждой строки."""
    scores = query @ reference.T
    best = scores.argmax(axis=1)
    return scores[np.arange(len(query)), best], np.asarray(labels)[best]


def save_map(path: Path, codec: DescriptorCodec, encoded: np.ndarray,
             ids: list[str], labels: list[str]) -> int:
    """Сохранить коды, параметры и индекс ID; вернуть реальные байты каталога."""
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "reference.npy", encoded)
    for key in ("mean", "components", "scales"):
        value = getattr(codec, key)
        if value is not None:
            np.save(path / f"{key}.npy", value)
    (path / "index.json").write_text(json.dumps({"kind": codec.kind, "ids": ids,
        "places": labels}, ensure_ascii=False, separators=(",", ":")) + "\n")
    return sum(file.stat().st_size for file in path.iterdir() if file.is_file())


def load_map(path: Path) -> tuple[DescriptorCodec, np.ndarray, list[str]]:
    """Восстановить кодек, reference-коды и места только из файлов карты."""
    index = json.loads((path / "index.json").read_text())
    optional = {name: np.load(path / f"{name}.npy") if (path / f"{name}.npy").is_file() else None
                for name in ("mean", "components", "scales")}
    return DescriptorCodec(index["kind"], **optional), np.load(path / "reference.npy"), index["places"]


def query_metrics(scores: np.ndarray, predicted: np.ndarray,
                  truth: list[str], threshold: float) -> dict:
    """Измерить известные места и неизвестные без настройки по query."""
    true = np.asarray(truth)
    accepted = scores >= threshold
    final = np.where(accepted, predicted, "unknown")
    places = sorted(set(true) - {"unknown"})
    known_recall = {place: float(np.mean(final[true == place] == place)) for place in places}
    return {"known_macro_recall": float(np.mean(list(known_recall.values()))),
            "unknown_recall": float(np.mean(final[true == "unknown"] == "unknown")),
            "coverage": float(accepted.mean()),
            "accepted_error": float(np.mean(predicted[accepted] != true[accepted])) if accepted.any() else 0.0,
            "known_recall_by_place": known_recall}


def run() -> list[dict]:
    """Зафиксировать каждый кодек и порог на reference/validation до query."""
    output = ROOT / ".lab/results/descriptor-codecs-2026-12-06"
    evidence = ROOT / "docs/lab_evidence/2026-12-06"
    rows = []
    for model in ("cosplace", "eigenplaces"):
        reference, ids, labels = load_split(model, "reference")
        validation, _, val_labels = load_split(model, "validation")
        frozen = []
        for kind in KINDS:
            codec = fit_codec(reference, kind)
            ref_codes = codec.encode(reference)
            ref_unit = codec.decoded_unit(ref_codes)
            val_unit = codec.decoded_unit(codec.encode(validation))
            val_scores, val_places = top_place(val_unit, ref_unit, labels)
            threshold = float(np.quantile(val_scores, .05))
            path = output / model / kind
            bytes_total = save_map(path, codec, ref_codes, ids, labels)
            # Повторный запуск поиска из файлов должен дать те же ответы.
            loaded_codes = np.load(path / "reference.npy")
            if not np.array_equal(loaded_codes, ref_codes):
                raise AssertionError("Коды изменились после сохранения")
            frozen.append((kind, codec, ref_unit, threshold, bytes_total,
                           float(np.mean(val_places == val_labels)), path))
        # Query читается только после сохранения всех вариантов и порогов.
        (output / model / "frozen-before-query.json").write_text(json.dumps([
            {"kind": kind, "threshold": threshold, "map_bytes": byte_count,
             "validation_top1_accuracy": val_accuracy}
            for kind, _, _, threshold, byte_count, val_accuracy, _ in frozen], indent=2) + "\n")
        query, _, truth = load_split(model, "query")
        for kind, codec, ref_unit, threshold, byte_count, val_accuracy, path in frozen:
            query_unit = codec.decoded_unit(codec.encode(query))
            elapsed = []
            for _ in range(20):
                start = perf_counter()
                scores, predicted = top_place(query_unit, ref_unit, labels)
                elapsed.append((perf_counter() - start) / len(query))
            loaded_codec, loaded_codes, loaded_labels = load_map(path)
            repeated_scores, repeated_places = top_place(
                loaded_codec.decoded_unit(loaded_codec.encode(query)),
                loaded_codec.decoded_unit(loaded_codes), loaded_labels)
            if not (np.array_equal(scores, repeated_scores)
                    and np.array_equal(predicted, repeated_places)):
                raise AssertionError(f"Повторный поиск изменил ответы: {model}/{kind}")
            metrics = query_metrics(scores, predicted, truth, threshold)
            rows.append({"model": model, "kind": kind, "map_bytes": byte_count,
                         "reference_shape": list(np.load(path / "reference.npy").shape),
                         "validation_top1_accuracy": val_accuracy,
                         "threshold": threshold,
                         "repeatable_after_reload": True,
                         "p95_search_seconds_per_query": float(np.quantile(elapsed, .95)),
                         **metrics})
    (evidence / "descriptor-codecs-c3.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, model in zip(axes, ("cosplace", "eigenplaces")):
        group = [row for row in rows if row["model"] == model]
        for row in group:
            axis.scatter(row["map_bytes"] / 1024, row["known_macro_recall"], s=45)
            axis.annotate(row["kind"], (row["map_bytes"] / 1024, row["known_macro_recall"]), fontsize=8)
        axis.set(xlabel="Размер карты, KiB", ylabel="Macro recall известных мест", title=model)
        axis.grid(alpha=.3)
    figure.tight_layout();figure.savefig(evidence / "descriptor-codecs-c3.png", dpi=140);plt.close(figure)
    return rows


if __name__ == "__main__":
    for row in run():
        print(row["model"], row["kind"], row["map_bytes"],
              round(row["known_macro_recall"], 3), round(row["unknown_recall"], 3))
