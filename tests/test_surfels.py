"""Проверки геометрического контракта surfel-дисков."""

import numpy as np
import open3d as o3d
import pytest

from uirs.maps.surfels import SurfelMap, from_cloud


def test_single_disk_mesh(tmp_path):
    """Один шестиугольный диск создаёт шесть треугольников радиуса r."""
    surfels = SurfelMap(np.array([[0., 0., 2.]]), np.array([[0., 0., 1.]]),
                        np.array([[1., 0., 0.]]), np.array([0.2]))
    path = tmp_path / "surfels.npz"
    surfels.save(path)
    mesh = SurfelMap.load(path).to_mesh()
    assert len(mesh.vertices) == 7
    assert len(mesh.triangles) == 6
    assert np.allclose(np.linalg.norm(np.asarray(mesh.vertices)[1:] - [0, 0, 2], axis=1), .2)


def test_empty_cloud():
    """Пустое облако не создаёт мнимую поверхность."""
    with pytest.raises(ValueError):
        from_cloud(o3d.geometry.PointCloud())
