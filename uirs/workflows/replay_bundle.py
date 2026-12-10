"""Покадровая RGB-локализация на открытой карте AWS Small House."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import softmax

from scripts.lab_replay_layered_map import (
    load_descriptors, physical_lengths, validation_rejection_threshold,
)
from uirs.methods.sequence_inference import transition_matrix
from uirs.research.evaluation import place_metrics
from uirs.research.lab import hash_file, write_json
from uirs.research.layered_map import LayeredMap
from uirs.workflows.recognized_route import recognized_route
from uirs.workflows.sequence_localization import aligned_reference_labels

TEMPERATURE = 0.07
RATE = 0.2
RECOVERY = 0.02
VISUAL_THRESHOLD = 0.9
HOUSE_DATA = Path(".lab/datasets/house-sequences-v1")
HOUSE_FEATURES = Path(".lab/features/house-sequences-v1/eigenplaces")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _asset(split, frame):
    return f"assets/{split}/{frame['rgb_sha256']}.png"


def _verify_pixels(frame):
    if hash_file(Path(frame["rgb"])) != frame["rgb_sha256"]:
        raise ValueError(f"Изменились пиксели {frame['id']}")


def _check_splits(*splits):
    used = set()
    for frames in splits:
        hashes = {row["rgb_sha256"] for row in frames}
        if used & hashes:
            raise ValueError("Повтор RGB между независимыми записями")
        used |= hashes


def check_encoders(reference, query):
    """Сверить веса, архитектуру и предобработку двух экспортов кэша."""
    keys = ("method", "checkpoint_sha256", "architecture_sha256", "layers_sha256",
            "resize_hw", "normalization")
    if any(reference[key] != query[key] for key in keys):
        raise ValueError("Параметры RGB-кодировщиков несовместимы")


class ReplayEngine:
    """Состояние причинного фильтра одного прохода с неизвестным начальным местом."""

    def __init__(self, place_map, reference_frames, vectors, threshold, goal):
        self.map = place_map
        self.graph = place_map.physical_graph
        self.nodes = list(place_map.place_ids)
        if goal not in self.nodes:
            raise ValueError(f"Неизвестная цель {goal}")
        self.goal = goal
        self.reference_frames = reference_frames
        self.vectors = vectors
        self.labels = aligned_reference_labels(list(place_map.observations),
                                               [row["id"] for row in reference_frames])
        self.columns = [np.flatnonzero(np.asarray(self.labels) == node) for node in self.nodes]
        if any(len(columns) == 0 for columns in self.columns):
            raise ValueError("Требуется эталон каждого места")
        self.threshold = threshold
        self.adjacency = (physical_lengths(place_map) > 0).astype(float)
        self.reset()

    def reset(self):
        """Начать независимую сессию с равномерным распределением мест."""
        self.last_stamp = None
        self.belief = np.full(len(self.nodes), 1. / len(self.nodes))

    def step(self, descriptor, stamp: float) -> dict:
        """Обработать один L2-вектор EigenPlaces и время, вернуть решение и объяснение."""
        vector = np.asarray(descriptor, dtype=self.vectors.dtype)
        if (vector.shape != (self.vectors.shape[1],) or not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1., atol=1e-4)):
            raise ValueError("Нужен конечный L2-нормированный дескриптор карты")
        if not np.isfinite(stamp) or self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("Время кадров должно строго возрастать")
        similarities = self.vectors @ vector
        best = [int(cols[similarities[cols].argmax()]) for cols in self.columns]
        scores = similarities[best].astype(float)
        weights = softmax(scores / TEMPERATURE)
        prior = self.belief
        if self.last_stamp is not None:
            transition = transition_matrix(self.adjacency, stamp - self.last_stamp, RATE)
            prior = (1 - RECOVERY) * (prior @ transition) + RECOVERY / len(self.nodes)
        posterior = softmax(np.log(prior) + scores / TEMPERATURE)
        self.belief, self.last_stamp = posterior, stamp
        rejected = bool(scores.max() < self.threshold)

        def prediction(values):
            index = values.argmax()
            return {"node": "unknown" if rejected else self.nodes[index],
                    "confidence": float(values[index]),
                    "posterior": dict(zip(self.nodes, values.tolist()))}

        independent, tracker = prediction(weights), prediction(posterior)
        route = recognized_route(self.graph, tracker["node"], self.goal)
        candidates = []
        for i in np.argsort(-scores, kind="stable"):
            frame = self.reference_frames[best[i]]
            candidates.append({"node": self.nodes[i], "score": float(scores[i]),
                               "reference_id": frame["id"], "rgb": _asset("reference", frame)})
        return {"candidates": candidates, "independent": independent, "tracker": tracker,
                "rejected": rejected, "route": route["route"], "route_status": route["status"],
                "route_length_m": route["cost_m"]}


def load_small_house(root: Path, goal: str = "kitchen") -> ReplayEngine:
    """Загрузить эталоны, проверить карту и калибровать отказ на известной validation."""
    root = Path(root)
    revision = root / ".lab/revision"
    dataset = revision / "house-dataset"
    features = revision / "house-features"
    place_map = LayeredMap.load(revision / "house-e2e/map.json")
    refs, vectors = load_descriptors(dataset, features, "reference")
    if any(a["rgb_sha256"] != b["rgb_sha256"] for a, b in zip(place_map.observations, refs)):
        raise ValueError("RGB карты не соответствует кэшу эталонов")
    labels = aligned_reference_labels(list(place_map.observations), [row["id"] for row in refs])
    for edge in place_map.physical_graph.edges:
        if hash_file(Path(edge["evidence_path"])) != edge["evidence_sha256"]:
            raise ValueError("Изменился сертификат физического перехода")
    check_encoders(_read(features / "model.json"), _read(root / HOUSE_FEATURES / "model.json"))
    validation, val_vectors = load_descriptors(root / HOUSE_DATA, root / HOUSE_FEATURES, "validation")
    truth = _read(root / HOUSE_DATA / "evaluation/validation.json")["labels"]
    if [r["id"] for r in truth] != [r["id"] for r in validation]:
        raise ValueError("ID разметки validation расходятся с измерениями")
    _check_splits(refs, validation)
    threshold = validation_rejection_threshold(val_vectors, vectors, labels,
        list(place_map.place_ids), [r["place"] in place_map.place_ids for r in truth])
    return ReplayEngine(place_map, refs, vectors, threshold, goal)


def _reference_map(root, engine):
    revision = root / ".lab/revision"
    references = []
    for frame, node in zip(engine.reference_frames, engine.labels):
        pose = _read(revision / "house-dataset/reference-capture/evaluation" /
                     (frame["id"] + ".json"))["actual_xyz_rpy"]
        references.append({"id": frame["id"], "node": node, "rgb": _asset("reference", frame),
                           "x": pose[0], "y": pose[1], "yaw": pose[5]})
    overlap = _read(revision / "house-graphs/results.json")
    if not overlap["reference_only"] or overlap["ids"] != [r["id"] for r in references]:
        raise ValueError("Граф перекрытия не соответствует эталонам")
    case = next(row for row in overlap["rows"] if row["threshold"] == 0.20)
    similarities = engine.vectors @ engine.vectors.T
    visual_edges, visual_pairs = [], []
    for i, node in enumerate(engine.nodes):
        for j in range(i + 1, len(engine.nodes)):
            score = float(similarities[np.ix_(engine.columns[i], engine.columns[j])].max())
            if (score >= VISUAL_THRESHOLD) != bool(engine.map.visual_adjacency[i][j]):
                raise ValueError("Визуальный слой не согласован с reference-дескрипторами")
            edge = {"source": node, "target": engine.nodes[j], "score": score}
            visual_pairs.append(edge)
            if score >= VISUAL_THRESHOLD:
                visual_edges.append(edge)
    fields = ("source", "target", "length_m", "evidence_kind", "evidence_sha256",
              "traversal_status", "traversal_evidence", "bidirectional")
    map_data = {
        "nodes": [{"id": n["id"], "x": n["center_xy"][0], "y": n["center_xy"][1],
                   "bounds_xy": n["bounds_xy"]} for n in engine.map.places],
        "edges": [{key: edge[key] for key in fields} for edge in engine.graph.edges],
        "visual_edges": visual_edges, "visual_pairs": visual_pairs, "visual_threshold": VISUAL_THRESHOLD,
        "selection": "Для локализации использованы все 32 эталона: 8 направлений на место.",
        "overlap": {"method": "greedy_dominating_set", "voxel_m": overlap["voxel_m"],
                    "threshold": case["threshold"], "edges": case["edge_data"],
                    "selected": case["selected"], "pixel_stride": overlap["pixel_stride"]},
    }
    return map_data, references


def _save_assets(frames, output, split):
    """Копировать точно те RGB-байты, которым соответствуют кэшированные признаки."""
    from hashlib import sha256
    for frame in frames:
        data = Path(frame["rgb"]).read_bytes()
        if sha256(data).hexdigest() != frame["rgb_sha256"]:
            raise ValueError(f"Изменились пиксели {frame['id']}")
        path = output / _asset(split, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or hash_file(path) != frame["rgb_sha256"]:
            path.write_bytes(data)


def evaluate_frames(frames, label_path):
    """Присоединить GT только к уже зафиксированным выходам локализации."""
    truth = _read(label_path)["labels"]
    if [row["id"] for row in truth] != [row["id"] for row in frames]:
        raise ValueError("Оценочные метки расходятся с сохранёнными прогнозами")
    expected = [r["place"] for r in truth]
    metrics = {}
    for method in ("independent", "tracker"):
        prediction = [f[method]["node"] for f in frames]
        metrics[method] = place_metrics(prediction, expected)
        metrics[method]["known_correct"] = sum(p == t and t != "unknown"
                                               for p, t in zip(prediction, expected))
        metrics[method]["unknown_rejected"] = sum(p == t == "unknown"
                                                  for p, t in zip(prediction, expected))
    return {"frames": [{"id": r["id"], "truth": r["place"], **{k: r[k] for k in ("x", "y", "yaw") if k in r}} for r in truth],
            "metrics": metrics}


def selection_ablation(root, engine, query, vectors, label_path):
    """Сравнить одинаковый бюджет направлений на место по отдельным проходам."""
    from uirs.research.view_selection import select_reference_views

    _, val_vectors = load_descriptors(root / HOUSE_DATA, root / HOUSE_FEATURES, "validation")
    labels = _read(root / HOUSE_DATA / "evaluation/validation.json")["labels"]
    known = [row["place"] in engine.nodes for row in labels]
    rows = {}
    for budget in (2, 4):
        for method in ("uniform", "facility"):
            columns = []
            for group in engine.columns:
                local = (np.arange(budget) * len(group) // budget if method == "uniform"
                         else select_reference_views(engine.vectors[group], budget, method))
                columns.append(group[local])
            selected = np.concatenate(columns)
            ref_labels = [engine.labels[i] for i in selected]
            threshold = validation_rejection_threshold(val_vectors, engine.vectors[selected],
                                                        ref_labels, engine.nodes, known)
            track = ReplayEngine(engine.map, engine.reference_frames, engine.vectors, threshold, engine.goal)
            track.columns = columns
            prediction = [{"id": frame["id"], **track.step(vec, frame["stamp"])}
                          for frame, vec in zip(query, vectors, strict=True)]
            rows[f"{method}-{budget}"] = (selected, threshold, prediction)
    return {
        method: {"reference_ids": [engine.reference_frames[i]["id"] for i in selected],
                 "threshold": threshold, **evaluate_frames(frames, label_path)["metrics"]}
        for method, (selected, threshold, frames) in rows.items()
    }


def evaluation_groups(frames, truth, references):
    """Разбить известные кадры по движению и по смещению от лучшего эталона."""
    refs = {r["id"]: r for r in references}
    groups = {}
    previous = None
    for frame, gt in zip(frames, truth, strict=True):
        if gt["truth"] != "unknown" and "x" in gt:
            ref = refs[frame["candidates"][0]["reference_id"]]
            distance = np.hypot(gt["x"]-ref["x"], gt["y"]-ref["y"])
            dyaw_deg = abs(np.degrees((gt["yaw"]-ref["yaw"]+np.pi) % (2*np.pi)-np.pi))
            names = ["shift_<1m" if distance < 1 else "shift_>=1m",
                     "angle_<45deg" if dyaw_deg < 45 else "angle_>=45deg"]
            if previous is not None and "x" in previous:
                dx = gt["x"]-previous["x"]
                names.append("x_increasing" if dx > .05 else "x_decreasing" if dx < -.05 else "x_stationary")
            for name in names:
                counts = groups.setdefault(name, {"count": 0, "independent": 0, "tracker": 0})
                counts["count"] += 1
                for method in ("independent", "tracker"):
                    counts[method] += int(frame[method]["node"] == gt["truth"])
        previous = gt
    return groups


def build_bundle(root, output, *, goal="kitchen", dataset=None, features=None, evaluate=True):
    """Собрать переносимый replay из отдельной RGB-записи и кэша проверенных векторов."""
    root, output = Path(root), Path(output)
    dataset = Path(dataset) if dataset is not None else root / HOUSE_DATA
    features = Path(features) if features is not None else root / HOUSE_FEATURES
    engine = load_small_house(root, goal)
    ref_model = _read(root / ".lab/revision/house-features/model.json")
    query_model = _read(features / "model.json")
    check_encoders(ref_model, query_model)
    query, vectors = load_descriptors(dataset, features, "query")
    validation = _read(root / HOUSE_DATA / "validation.json")["frames"]
    _check_splits(engine.reference_frames, validation, query)
    map_data, refs = _reference_map(root, engine)
    _save_assets(engine.reference_frames, output, "reference")
    _save_assets(query, output, "query")
    frames, durations_ms = [], []
    for frame, vector in zip(query, vectors):
        start = perf_counter()
        result = engine.step(vector, frame["stamp"])
        durations_ms.append(1000 * (perf_counter() - start))
        frames.append({"id": frame["id"], "t": frame["stamp"] - query[0]["stamp"],
                       "latency_ms": durations_ms[-1],
                       "rgb": _asset("query", frame), **result})
    if not frames:
        raise ValueError("Пустая запись query")
    write_json(output / "predictions.json", frames)
    evaluation = evaluate_frames(frames, dataset / "evaluation/query.json") if evaluate else None
    if evaluate:
        evaluation["selection"] = selection_ablation(root, engine, query, vectors,
                                                      dataset / "evaluation/query.json")
        evaluation["groups"] = evaluation_groups(frames, evaluation["frames"], refs)
    bundle = {
        "schema_version": 1, "scene": "AWS Small House", "model": "EigenPlaces", "goal": goal,
        "map": map_data, "references": refs, "frames": frames, "evaluation": evaluation,
        "settings": {"temperature": TEMPERATURE, "rate_per_second": RATE, "recovery": RECOVERY,
                     "validation_quantile": 0.05},
        "summary": {"frame_count": len(frames), "reference_count": len(refs),
                    "validation_count": len(validation), "rejection_threshold": engine.threshold,
                    "engine_ms": {"total": sum(durations_ms), "per_frame_mean": np.mean(durations_ms),
                                  "p95": np.percentile(durations_ms, 95)},
                    "rejected_count": sum(row["rejected"] for row in frames)},
        "provenance": {
            "reference_session": "revision-house-reference", "validation_session": "house-route-validation",
            "query_session": Path(_read(dataset / "query.json").get("session") or dataset).name,
            "map_sha256": hash_file(root / ".lab/revision/house-e2e/map.json"),
            "reference_index_sha256": hash_file(root / ".lab/revision/house-dataset/reference.json"),
            "validation_index_sha256": hash_file(root / HOUSE_DATA / "validation.json"),
            "query_index_sha256": hash_file(dataset / "query.json"),
            "query_features_sha256": hash_file(features / "query.npy"),
            "reference_features_sha256": hash_file(root / ".lab/revision/house-features/reference.npy"),
            "checkpoint_sha256": ref_model["checkpoint_sha256"],
            "reference_adapter_sha256": ref_model["adapter_sha256"],
            "query_adapter_sha256": query_model["adapter_sha256"],
            "query_GT_used_for_inference": False, "query_depth_or_odometry_used": False,
            "cross_split_RGB_duplicates": 0, "selection_applied_to_localizer": False,
            "timing_scope": "Поиск по готовому RGB-дескриптору, фильтр и Дейкстра; без кодирования RGB и I/O.",
        },
    }
    write_json(output / "bundle.json", bundle)
    return bundle



def occlusion_stress(root, output, bundle):
    """Парный контроль по сохранённому RGB с фиксированной маской нижней четверти."""
    from PIL import Image, ImageDraw

    from uirs.methods.vpr import ResNetGeMEncoder

    engine = load_small_house(root, bundle["goal"])
    hub = Path.home() / ".cache/torch/hub"
    encoder = ResNetGeMEncoder(hub / "checkpoints/ResNet18_512_eigenplaces.pth",
                               hub / "gmberton_eigenplaces_main/eigenplaces_model")
    check_encoders(_read(root / ".lab/revision/house-features/model.json"),
                   {**encoder.metadata, "method": "eigenplaces"})
    outcomes = []
    encode_ms = []
    for frame in bundle["frames"]:
        with Image.open(output / frame["rgb"]) as raw:
            image = raw.convert("RGB")
        ImageDraw.Draw(image).rectangle((0, (3 * image.height) // 4, image.width, image.height),
                                         fill=(128, 128, 128))
        start = perf_counter()
        descriptor = encoder.encode([image])[0]
        encode_ms.append((perf_counter() - start) * 1000)
        outcomes.append(engine.step(descriptor, frame["t"]))
    truth = [row["truth"] for row in bundle["evaluation"]["frames"]]
    return {"mask": "bottom 25%, RGB (128,128,128)", "threshold": engine.threshold,
            "encoder_p50_ms": float(np.median(encode_ms)),
            **{method: place_metrics([r[method]["node"] for r in outcomes], truth)
               for method in ("independent", "tracker")}}


def compare_cosplace(root, dataset, features, bundle):
    """Проверить CosPlace на тех же сессиях, порог отдельно калибровать на validation."""
    engine = load_small_house(root, bundle["goal"])
    refs, ref_vectors = load_descriptors(root / ".lab/revision/house-dataset", features, "reference")
    val, val_vectors = load_descriptors(root / HOUSE_DATA, features, "validation")
    dataset = dataset or root / HOUSE_DATA
    query, vectors = load_descriptors(dataset, features, "query")
    val_labels = _read(root / HOUSE_DATA / "evaluation/validation.json")["labels"]
    if [r["id"] for r in val] != [r["id"] for r in val_labels]:
        raise ValueError("Разметка validation не совпадает с RGB")
    known = [r["place"] in engine.nodes for r in val_labels]
    threshold = validation_rejection_threshold(val_vectors, ref_vectors, engine.labels, engine.nodes, known)
    model = ReplayEngine(engine.map, refs, ref_vectors, threshold, engine.goal)
    prediction = [{"id": frame["id"], **model.step(vec, frame["stamp"])}
                  for frame, vec in zip(query, vectors, strict=True)]
    return {"model": "CosPlace", "threshold": threshold, "encoder": {
                k: v for k, v in _read(features / "model.json").items() if k not in {"checkpoint", "layers"}},
            **evaluate_frames(prediction, dataset / "evaluation/query.json")["metrics"]}
