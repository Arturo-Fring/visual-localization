"""Проверки независимости и физического графа будущего набора."""

import copy
import json
from pathlib import Path

import pytest

from uirs.research.dataset_design import inspect_dataset_design


CONFIG = Path(__file__).resolve().parents[1] / "configs/scenarios/loop-house-dataset-v1.json"


def load_config() -> dict:
    """Открыть только проектную конфигурацию без запуска Gazebo."""
    return json.loads(CONFIG.read_text())


def test_design_has_cycles_branches_and_distinct_sessions() -> None:
    """Проверить два и более цикла, тупики и полный reference-обход."""
    report = inspect_dataset_design(load_config())
    assert report["independent_cycles"] >= 2
    assert {"S", "Ucal", "Utest"} <= set(report["degree_one_branches"])


def test_rejects_split_leakage_and_route_gap() -> None:
    """Unknown test и непроходимый шаг не должны попасть в проект."""
    config = load_config()
    leaked = copy.deepcopy(config)
    leaked["sessions"][0]["route"].append("Utest")
    with pytest.raises(ValueError):
        inspect_dataset_design(leaked)
    broken = copy.deepcopy(config)
    broken["sessions"][0]["route"][1] = "E2"
    with pytest.raises(ValueError, match="Разрыв"):
        inspect_dataset_design(broken)
