#!/usr/bin/env python3
"""Воспроизвести RGB VPR-последовательность с независимыми графовыми слоями карты."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.workflows.recognized_route import recognized_route
from uirs.research.evaluation import place_metrics
from uirs.research.lab import hash_file, write_json
from uirs.research.layered_map import LayeredMap
from uirs.workflows.sequence_localization import aligned_reference_labels, infer_all, node_scores


def load_descriptors(dataset: Path, features: Path, split: str) -> tuple[list[dict], np.ndarray]:
    """Читать N×D кэш только при совпадении индекса, ID и хешей данных."""
    index_path = dataset / f"{split}.json"
    info = json.loads((features / f"{split}.json").read_text())
    frames = json.loads(index_path.read_text())["frames"]
    vector_path = features / f"{split}.npy"
    if (info["input_sha256"] != hash_file(index_path) or
            info["ids"] != [row["id"] for row in frames] or
            info["descriptors_sha256"] != hash_file(vector_path)):
        raise ValueError(f"{split} descriptor provenance/identity mismatch")
    vectors = np.load(vector_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(frames) or not np.isfinite(vectors).all():
        raise ValueError(f"{split} descriptor array invalid")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError(f"{split} descriptors must be L2-normalized for cosine scoring")
    return frames, vectors


def physical_lengths(place_map: LayeredMap) -> np.ndarray:
    """Использовать проверенные длины переходов; ноль означает отсутствие прямого ребра."""
    nodes = place_map.place_ids
    result = np.zeros((len(nodes), len(nodes)), dtype=float)
    for edge in place_map.physical_graph.edges:
        first, second = nodes.index(edge["source"]), nodes.index(edge["target"])
        result[first, second] = edge["length_m"]
        if edge.get("bidirectional", True):
            result[second, first] = edge["length_m"]
    if not np.any(result):
        raise ValueError("Replay requires observed physical edges")
    return result


def validation_rejection_threshold(
    vectors: np.ndarray, references: np.ndarray, labels: list[str],
    nodes: list[str], known: list[bool],
) -> float:
    """Взять 5%-квантиль максимального сходства по известным validation-кадрам."""
    if len(known) != len(vectors) or not any(known):
        raise ValueError("Need aligned known validation frames")
    scores = node_scores(vectors @ references.T, labels, nodes)
    return float(np.quantile(scores.max(axis=1)[known], 0.05))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_default = ROOT / ".lab/datasets/house-sequences-v1"
    parser.add_argument("--map", type=Path, default=dataset_default / "layered-map.json")
    parser.add_argument("--dataset", type=Path, default=dataset_default)
    parser.add_argument("--features", type=Path, default=ROOT / ".lab/features/house-sequences-v1/eigenplaces")
    parser.add_argument("--visual-graph", type=str,
                        help="Named graph in a v2 map; defaults to manifest selection")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--goal", help="Цель маршрута от места, распознанного по RGB")
    parser.add_argument("--query-limit", type=int, default=0,
                        help="Positive count for a bounded regression; 0 means complete query")
    args = parser.parse_args()
    if args.query_limit < 0 or args.output.exists():
        parser.error("Query limit must be nonnegative and output must be new")
    place_map = LayeredMap.load(args.map)
    if args.visual_graph and args.visual_graph not in place_map.visual_graphs:
        parser.error("Requested visual graph is not in the map")
    visual_graph = (place_map.visual_graph(args.visual_graph) if args.visual_graph
                    else place_map.visual_adjacency)
    if visual_graph is None:
        parser.error("This comparison requires an explicit visual graph layer")
    nodes = list(place_map.place_ids)
    reference_frames, reference = load_descriptors(args.dataset, args.features, "reference")
    validation_frames, validation = load_descriptors(args.dataset, args.features, "validation")
    query_frames, query = load_descriptors(args.dataset, args.features, "query")
    pixel_sets = [{row["rgb_sha256"] for row in frames}
                  for frames in (reference_frames, validation_frames, query_frames)]
    if any(left & right for i, left in enumerate(pixel_sets) for right in pixel_sets[i + 1:]):
        raise ValueError("RGB duplicates across reference, validation and query")
    labels = aligned_reference_labels(list(place_map.observations),
                                      [row["id"] for row in reference_frames])
    if any(a["rgb_sha256"] != b["rgb_sha256"]
           for a, b in zip(place_map.observations, reference_frames)):
        raise ValueError("Map reference pixels differ from descriptor inputs")
    if reference.shape[1] != validation.shape[1] or reference.shape[1] != query.shape[1]:
        raise ValueError("Descriptor dimensions differ across splits")

    validation_truth = json.loads((args.dataset / "evaluation/validation.json").read_text())["labels"]
    if [row["id"] for row in validation_truth] != [row["id"] for row in validation_frames]:
        raise ValueError("Validation identities disagree")
    known = [row["place"] in nodes for row in validation_truth]
    threshold = validation_rejection_threshold(validation, reference, labels, nodes, known)

    if args.query_limit:
        query_frames, query = query_frames[:args.query_limit], query[:args.query_limit]
    scores = node_scores(query @ reference.T, labels, nodes)
    inference = infer_all(scores, [row["stamp"] for row in query_frames],
                          physical_lengths(place_map),
                          np.asarray(visual_graph),
                          [row["odom_distance_m"] for row in query_frames])
    rejected = scores.max(axis=1) < threshold
    predictions = {}
    for name, result in inference.items():
        predicted = [nodes[i] for i in result["prediction"]]
        predictions[name] = {
            "ids": [row["id"] for row in query_frames],
            "prediction": ["unknown" if reject else node for reject, node in zip(rejected, predicted)],
            "causal": result["causal"],
            "posterior": None if result["posterior"] is None else result["posterior"].tolist(),
        }
    if args.goal is not None:
        graph = place_map.physical_graph
        route_rows = [{"id": frame["id"], "rgb": frame["rgb"],
                       **recognized_route(graph, start, args.goal)}
                      for frame, start in zip(query_frames, predictions["image"]["prediction"])]
        write_json(args.output / "routes.json", route_rows)
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "inputs.json", {
        "map": str(args.map.resolve()), "map_sha256": hash_file(args.map),
        "dataset": str(args.dataset.resolve()), "features": str(args.features.resolve()),
        "visual_graph": args.visual_graph or "manifest_default",
        "feature_model_sha256": hash_file(args.features / "model.json"),
        "query_limit": args.query_limit, "reference_count": len(reference_frames),
        "validation_count": len(validation_frames), "query_count": len(query_frames),
        "rejection_threshold": threshold, "known_validation_count": sum(known),
        "temperature": 0.07, "rate_per_second": 0.2, "recovery": 0.02,
        "query_GT_used_for_inference": False,
    })
    # Evaluation boundary: no query GT has been read before predictions exist.
    truth = json.loads((args.dataset / "evaluation/query.json").read_text())["labels"]
    if [row["id"] for row in truth[:len(query_frames)]] != [row["id"] for row in query_frames]:
        raise ValueError("Query evaluation identities disagree")
    expected = [row["place"] for row in truth[:len(query_frames)]]
    evaluation = {name: place_metrics(record["prediction"], expected,
        None if record["posterior"] is None else np.asarray(record["posterior"]))
        for name, record in predictions.items()}
    if args.goal is not None:
        import networkx as nx

        # Независимая проверка пути по направленным рёбрам и их длинам.
        oracle = nx.DiGraph()
        oracle.add_nodes_from(graph.nodes)
        for edge in graph.edges:
            a, b = edge["source"], edge["target"]
            oracle.add_edge(a, b, weight=edge["cost"])
            if edge.get("bidirectional", True):
                oracle.add_edge(b, a, weight=edge["cost"])
        counts = {"correct_route": 0, "wrong_start": 0, "known_rejected": 0,
                  "unknown_rejected": 0, "unreachable_known": 0}
        for row, actual in zip(route_rows, expected):
            start, path = row["start"], row["route"]
            if start == "unknown":
                if path or row["cost_m"] is not None:
                    raise ValueError("Route emitted for unknown start")
                key = "known_rejected" if actual in nodes else "unknown_rejected"
            elif not nx.has_path(oracle, start, args.goal):
                if row["status"] != "unreachable" or path or row["cost_m"] is not None:
                    raise ValueError("Invalid unreachable route")
                key = "unreachable_known" if actual == start else "wrong_start"
            else:
                optimum = nx.shortest_path_length(oracle, start, args.goal, weight="weight")
                if (not path or path[0] != start or path[-1] != args.goal
                        or not np.isclose(nx.path_weight(oracle, path, "weight"), optimum)
                        or not np.isclose(row["cost_m"], optimum)):
                    raise ValueError("Invalid physical route or cost")
                key = "correct_route" if actual == start else "wrong_start"
            counts[key] += 1
        write_json(args.output / "route-evaluation.json", counts)
    write_json(args.output / "evaluation.json", evaluation)
    print(json.dumps({"output": str(args.output), "query_frames": len(query_frames),
                      "methods": list(evaluation), "image_known_accuracy": evaluation["image"]["known_accuracy"]}))


if __name__ == "__main__":
    main()
