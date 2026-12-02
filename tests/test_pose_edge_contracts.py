"""Метрические и безмасштабные рёбра не должны смешиваться при оптимизации."""

import numpy as np
import pytest

from uirs.geometry.pose_edges import RelativePoseEdge, rotation_edges_from_graph
from uirs.research.pose_map import integrate_pose_forest
from uirs.research.pose_optimization import optimize_pose_graph


def test_unknown_scale_edge_is_valid_for_rotation_but_not_metric_map() -> None:
    transform = np.eye(4)
    transform[0, 3] = 1.0
    edge = {"source": "a", "target": "b", "status": "estimated",
            "T_second_first": transform.tolist(), "translation_scale": "unknown"}
    parsed = RelativePoseEdge.from_mapping(edge)
    assert parsed.first == "a" and parsed.second == "b"
    assert parsed.translation_scale == "unknown"
    assert len(rotation_edges_from_graph(["a", "b"], [edge])) == 1
    with pytest.raises(ValueError, match="metric"):
        integrate_pose_forest(["a", "b"], [edge])
    with pytest.raises(ValueError, match="metric"):
        optimize_pose_graph(["a", "b"], [edge])


def test_metric_source_target_edge_runs_in_existing_pgo() -> None:
    transform = np.eye(4)
    transform[0, 3] = -2.0
    result = optimize_pose_graph(["a", "b"], [{
        "source": "a", "target": "b", "status": "estimated",
        "T_second_first": transform.tolist(), "translation_scale": "metric",
    }])
    assert result["nodes"]["b"]["T_component_camera"][0][3] == pytest.approx(2)


def test_relative_pose_contract_checks_rotation_and_direction() -> None:
    reflected = np.diag([-1., 1., 1., 1.])
    with pytest.raises(ValueError, match=r"SE\(3\)"):
        RelativePoseEdge.from_mapping({"first": "a", "second": "b",
                                            "T_second_first": reflected.tolist(),
                                            "translation_scale": "metric"})
    with pytest.raises(ValueError, match="distinct"):
        RelativePoseEdge.from_mapping({"first": "a", "second": "a",
                                            "T_second_first": np.eye(4).tolist()})


def test_missing_scale_requires_explicit_legacy_compatibility() -> None:
    row = {"first": "a", "second": "b", "T_second_first": np.eye(4).tolist()}
    with pytest.raises(ValueError, match="translation_scale"):
        RelativePoseEdge.from_mapping(row)
    assert RelativePoseEdge.from_mapping(row, legacy_metric=True).translation_scale == "metric"
