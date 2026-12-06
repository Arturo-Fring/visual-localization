"""Проверки сохранения, общего хранения и слияния локальных подкарт."""

import json
import numpy as np
import pytest

from uirs.maps.local_submaps import LocalSubmap, load_submaps, merge_submaps, save_submaps
from uirs.maps.rgbd_surfaces import RgbdView, point_cloud


def sample(name: str, x: float) -> RgbdView:
    """Создать маленькое метрическое наблюдение с явной оптической позой."""
    pose = np.eye(4)
    pose[0, 3] = x
    return RgbdView(name, np.zeros((2, 2, 3), dtype=np.uint8),
                    np.array([[1., np.nan], [2., 3.]]), np.eye(3), pose)


def test_shared_storage_and_merge(tmp_path):
    """Повторяющийся вид хранится однократно и восстанавливается по двум группам."""
    first, second = sample("a", 0), sample("b", 1)
    groups = [LocalSubmap("left", np.array([0., 0., 0.]), (first, second)),
              LocalSubmap("right", np.array([1., 0., 0.]), (second,))]
    save_submaps(groups, tmp_path)
    assert len(list((tmp_path / "views").glob("*.npz"))) == 2
    restored = load_submaps(tmp_path)
    assert [len(group.views) for group in restored] == [2, 1]
    merged = merge_submaps(restored)
    assert [view.name for view in merged.views] == ["a", "b"]
    assert np.allclose(merged.center_world_m, [.5, 0, 0])


def test_conflicting_shared_view():
    """Одинаковый ID с разными позами не допускает молчаливого слияния."""
    groups = [LocalSubmap("a", np.zeros(3), (sample("same", 0),)),
              LocalSubmap("b", np.zeros(3), (sample("same", 1),))]
    with pytest.raises(ValueError, match="Конфликт"):
        merge_submaps(groups)


def test_manifest_integrity(tmp_path):
    """Повреждение файла наблюдения обнаруживается при загрузке."""
    save_submaps([LocalSubmap("a", np.zeros(3), (sample("a", 0),))], tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    path = tmp_path / manifest["views"]["a"]["file"]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        load_submaps(tmp_path)


def test_strided_rgbd_buffer():
    """Подвыборка пикселей остаётся допустимым входом Open3D."""
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.ones((8, 8), dtype=np.float32)
    view = RgbdView("stride", rgb, depth, np.eye(3), np.eye(4))
    assert len(point_cloud(view, stride=4).points) == 4
