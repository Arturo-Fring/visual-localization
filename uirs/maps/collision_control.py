"""Контроль RGB-D кандидатов по исходным collision-мешам Gazebo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class CollisionInstance:
    """Экземпляр меша в мировой системе Gazebo, метры и радианы XYZ RPY."""

    name: str
    mesh_path: Path
    xyz_rpy: tuple[float, float, float, float, float, float]
    scale_xyz: tuple[float, float, float]


def instances_from_expanded_sdf(sdf: Path, source_root: Path) -> list[CollisionInstance]:
    """Прочитать меши и позы из развёрнутого `gz sdf -p` мира.

    Поддерживаются только модели с одной статической позой и нулевыми
    локальными позами звена/collision. Иные преобразования отвергаются,
    чтобы не получить ложную карту. `file://models/...` разрешается от
    корня исходного репозитория мира. Проверка существования файлов
    выполняется вызывающим сценарием: отсутствующий ресурс сохраняется
    как измеренный дефект исходной сцены.
    """
    root = ET.parse(sdf).getroot()
    if root.findall(".//model/model"):
        raise ValueError("Вложенные модели требуют композиции родительских поз")
    def relative(pose):
        return (pose.get("relative_to") or pose.get("frame")) if pose is not None else None

    result = []
    for model in root.findall(".//model"):
        if relative(model.find("pose")):
            raise ValueError("Поза модели должна быть задана в мире")
        model_pose = _pose(model.findtext("pose"))
        aliases = {
            frame.get("name") for frame in model.findall("./frame")
            if relative(frame.find("pose")) == "__model__" and not any(_pose(frame.findtext("pose")))
        }
        for link in model.findall("./link"):
            if relative(link.find("pose")) not in ("", None, "__model__", *aliases):
                raise ValueError(f"Неподдерживаемая система отсчёта звена: {model.get('name')}")
            if any(abs(value) > 1e-5 for value in _pose(link.findtext("pose"))):
                raise ValueError(f"Неподдерживаемая поза звена: {model.get('name')}")
            for collision in link.findall("./collision"):
                if relative(collision.find("pose")):
                    raise ValueError(f"Неподдерживаемая система отсчёта collision: {model.get('name')}")
                if any(abs(value) > 1e-5 for value in _pose(collision.findtext("pose"))):
                    raise ValueError(f"Неподдерживаемая поза collision: {model.get('name')}")
                uri = collision.findtext("./geometry/mesh/uri")
                if uri is None:
                    raise ValueError(f"Нужен mesh collision: {model.get('name')}")
                if not uri.startswith("file://models/"):
                    raise ValueError(f"Неизвестный URI: {uri}")
                scale = tuple(float(part) for part in
                              collision.findtext("./geometry/mesh/scale", "1 1 1").split())
                if len(scale) != 3 or not np.isfinite(scale).all() or any(value <= 0 for value in scale):
                    raise ValueError(f"Некорректный масштаб меша: {uri}")
                result.append(CollisionInstance(model.get("name", ""),
                                                source_root / uri.removeprefix("file://"),
                                                model_pose, scale))
    return result


def _pose(text: str | None) -> tuple[float, float, float, float, float, float]:
    """Прочитать SDF-позу XYZ RPY, считая отсутствие позы тождеством."""
    values = tuple(map(float, text.split())) if text else (0.,) * 6
    if len(values) != 6 or not np.isfinite(values).all():
        raise ValueError("Ожидается поза XYZ RPY")
    return values


def collision_surface_cells(instances: list[CollisionInstance], ply_dir: Path,
                            voxel_m: float = .25, z_min_m: float = .05,
                            z_max_m: float = 1.4) -> set[tuple[int, int]]:
    """Вокселизировать поверхности collision-мешей в XY-проекции корпуса.

    Assimp уже перевёл единицы DAE в метры; экспортирующий CLI возвращает
    оси из Y_UP в Gazebo Z_UP. Для модели строится T_world_model из XYZ RPY,
    затем применяется scale меша. Включаются только поверхностные воксели
    с центром z в диапазоне высоты корпуса; это не твёрдое заполнение
    замкнутого объёма и не проверка контакта всей формы youBot.
    """
    if voxel_m <= 0 or z_min_m < 0 or z_max_m <= z_min_m:
        raise ValueError("Некорректное разрешение или высота корпуса")
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    cached = {}
    cells: set[tuple[int, int]] = set()
    for instance in instances:
        if not instance.mesh_path.exists():
            continue
        ply = ply_dir / f"{instance.mesh_path.parent.parent.name}.ply"
        if not ply.exists():
            raise FileNotFoundError(ply)
        if ply not in cached:
            cached[ply] = o3d.io.read_triangle_mesh(str(ply))
            if cached[ply].is_empty():
                raise ValueError(f"Пустой collision-меш: {ply}")
        mesh = o3d.geometry.TriangleMesh(cached[ply])
        vertices = np.asarray(mesh.vertices)
        vertices *= np.asarray(instance.scale_xyz)
        xyz = np.asarray(instance.xyz_rpy[:3])
        rotation = Rotation.from_euler("xyz", instance.xyz_rpy[3:]).as_matrix()
        mesh.vertices = o3d.utility.Vector3dVector(vertices @ rotation.T + xyz)
        # Отдельная горизонтальная плоскость пола не препятствует базе.
        if mesh.get_axis_aligned_bounding_box().max_bound[2] <= z_min_m:
            continue
        grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh(mesh, voxel_m)
        for voxel in grid.get_voxels():
            center = grid.get_voxel_center_coordinate(voxel.grid_index)
            if z_min_m <= center[2] <= z_max_m:
                cells.add((int(np.floor(center[0] / voxel_m)),
                           int(np.floor(center[1] / voxel_m))))
    return cells
