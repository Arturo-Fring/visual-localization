"""Локальная карта ориентированных поверхностных дисков из облака Open3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class SurfelMap:
    """Центры, единичные нормали, RGB и радиусы дисков в мировой системе, метры."""

    points_m: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    radii_m: np.ndarray

    def __post_init__(self) -> None:
        """Проверить синхронные размеры N×3 и положительные радиусы N."""
        n = len(self.points_m)
        if (self.points_m.shape != (n, 3) or self.normals.shape != (n, 3)
                or self.colors.shape != (n, 3) or self.radii_m.shape != (n,)
                or not np.isfinite(self.points_m).all()
                or not np.isfinite(self.normals).all()
                or not np.isfinite(self.radii_m).all()
                or np.any(self.radii_m <= 0)):
            raise ValueError("Несогласованные массивы surfel-карты")
        if n and not np.allclose(np.linalg.norm(self.normals, axis=1), 1.0, atol=1e-4):
            raise ValueError("Нормали должны быть единичными")

    def save(self, path: Path) -> None:
        """Сохранить геометрию в NPZ без потери метрических единиц."""
        np.savez_compressed(path, points_m=self.points_m, normals=self.normals,
                            colors=self.colors, radii_m=self.radii_m)

    @classmethod
    def load(cls, path: Path) -> "SurfelMap":
        """Восстановить карту и повторить проверку размерностей."""
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[name] for name in ("points_m", "normals", "colors", "radii_m")))

    def to_mesh(self, sides: int = 6) -> o3d.geometry.TriangleMesh:
        """Аппроксимировать каждый диск веером треугольников для ray casting.

        У каждой нормали выбирается ортогональный базис (e1,e2). Вершины
        центра p+r(cosθ e1+sinθ e2) задают плоский диск радиуса r [м].
        Диски двусторонние; ориентация нормали из облака может быть
        неоднозначна. Это геометрия наблюдённой поверхности, без
        заполнения неизвестных промежутков между разными дисками.
        """
        if sides < 3:
            raise ValueError("Диск требует не менее трёх сторон")
        points = self.points_m
        normals = self.normals
        axis = np.tile([0.0, 0.0, 1.0], (len(points), 1))
        axis[np.abs(normals[:, 2]) > 0.9] = [1.0, 0.0, 0.0]
        e1 = np.cross(normals, axis)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(normals, e1)
        angles = np.arange(sides) * (2 * np.pi / sides)
        ring = points[:, None, :] + self.radii_m[:, None, None] * (
            np.cos(angles)[None, :, None] * e1[:, None, :]
            + np.sin(angles)[None, :, None] * e2[:, None, :]
        )
        vertices = np.concatenate((points[:, None, :], ring), axis=1).reshape(-1, 3)
        base = np.arange(len(points))[:, None] * (sides + 1)
        corner = np.arange(sides)[None, :] + 1
        triangles = np.stack((np.broadcast_to(base, (len(points), sides)),
                              base + corner, base + (corner % sides) + 1), axis=-1).reshape(-1, 3)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles.astype(np.int32))
        mesh.vertex_colors = o3d.utility.Vector3dVector(
            np.repeat(self.colors, sides + 1, axis=0))
        return mesh


def from_cloud(cloud: o3d.geometry.PointCloud, radius_m: float = 0.06,
               normal_neighbours: int = 24) -> SurfelMap:
    """Оценить нормали локальной PCA и назначить общий радиус дисков.

    Из одного слитого облака нельзя восстановить поддержку каждого
    surfel несколькими независимыми кадрами; радиус — явный параметр,
    а нормали остаются неориентированными. Метод использует Open3D KNN.
    """
    if radius_m <= 0 or normal_neighbours < 3 or len(cloud.points) == 0:
        raise ValueError("Нужны точки, положительный радиус и KNN ≥3")
    work = o3d.geometry.PointCloud(cloud)
    work.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=normal_neighbours))
    normals = np.asarray(work.normals).copy()
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    n = len(normals)
    colors = np.asarray(work.colors).copy()
    if colors.shape != (n, 3):
        colors = np.zeros((n, 3))
    return SurfelMap(np.asarray(work.points).copy(), normals, colors,
                     np.full(n, radius_m, dtype=float))
