"""Поверхностные представления и виртуальный вид из метрических RGB-D наблюдений."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class RgbdView:
    """RGB H×W×3, глубина H×W в метрах и T_world_optical 4×4."""

    name: str
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_world_optical: np.ndarray

    def __post_init__(self) -> None:
        """Проверить синхронные размеры и геометрический контракт входа."""
        if self.depth_m.ndim != 2:
            raise ValueError("Expected H×W optical depth")
        height, width = self.depth_m.shape
        if (self.rgb.shape != (height, width, 3) or self.K.shape != (3, 3)
                or self.T_world_optical.shape != (4, 4)
                or self.K[0, 0] <= 0 or self.K[1, 1] <= 0
                or not np.isfinite(self.K).all()
                or not np.isfinite(self.T_world_optical).all()
                or not np.allclose(self.K[2], [0, 0, 1])
                or not np.allclose([self.K[0, 1], self.K[1, 0]], 0)
                or not np.allclose(self.T_world_optical[:3, :3].T @
                                   self.T_world_optical[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(self.T_world_optical[:3, :3]), 1, atol=1e-6)
                or not np.allclose(self.T_world_optical[3], [0, 0, 0, 1])):
            raise ValueError("Invalid aligned RGB-D view")


def open3d_rgbd(view: RgbdView, depth_trunc_m: float = 8.0) -> o3d.geometry.RGBDImage:
    """Передать Z-глубину в метрах Open3D без изменения калибровки."""
    depth = np.where(np.isfinite(view.depth_m) & (view.depth_m > 0),
                     view.depth_m, 0).astype(np.float32)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(view.rgb, dtype=np.uint8)),
        o3d.geometry.Image(np.ascontiguousarray(depth)), depth_scale=1.0,
        depth_trunc=depth_trunc_m, convert_rgb_to_intensity=False)


def intrinsic(view: RgbdView) -> o3d.camera.PinholeCameraIntrinsic:
    """Создать pinhole-калибровку Open3D для исходного разрешения."""
    height, width = view.depth_m.shape
    return o3d.camera.PinholeCameraIntrinsic(width, height, view.K[0, 0],
                                             view.K[1, 1], view.K[0, 2], view.K[1, 2])


def point_cloud(view: RgbdView, stride: int = 1) -> o3d.geometry.PointCloud:
    """Обратить проекцию RGB-D в метрическое облако мировой системы.

    При stride>1 берётся регулярная подсетка пикселей с пересчитанной K;
    дисторсия отсутствует. Истинная поза допустима только как явно
    помеченный режим идеальной одометрии либо для оценки.
    """
    if stride < 1:
        raise ValueError("stride must be positive")
    if stride == 1:
        sampled = view
    else:
        k = view.K.copy()
        k[0] /= stride
        k[1] /= stride
        sampled = RgbdView(view.name, view.rgb[::stride, ::stride],
                           view.depth_m[::stride, ::stride], k, view.T_world_optical)
    cloud = o3d.geometry.PointCloud.create_from_rgbd_image(open3d_rgbd(sampled),
                                                            intrinsic(sampled))
    cloud.transform(sampled.T_world_optical)
    return cloud


def merge_clouds(views: list[RgbdView], voxel_m: float = 0.05) -> o3d.geometry.PointCloud:
    """Объединить облака и удалить повторы Open3D voxel downsampling."""
    if not views or voxel_m <= 0:
        raise ValueError("Need views and positive voxel size")
    merged = o3d.geometry.PointCloud()
    for view in views:
        merged += point_cloud(view)
    return merged.voxel_down_sample(voxel_m)


def integrate_tsdf(views: list[RgbdView], voxel_m: float = 0.1,
                   truncation_m: float = 0.3) -> tuple[o3d.pipelines.integration.ScalableTSDFVolume,
                                                       o3d.geometry.TriangleMesh]:
    """Интегрировать локальную RGB-D подкарты через Open3D TSDF.

    TSDF хранит усечённое знаковое расстояние в метрах; каждая камера
    передаётся как T_camera_world. Слияние с GT-позами — верхний ориентир,
    не RGB-only реконструкция. Возвращается том и извлечённая mesh-поверхность.
    """
    if not views or voxel_m <= 0 or truncation_m <= voxel_m:
        raise ValueError("Invalid TSDF parameters")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_m, sdf_trunc=truncation_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for view in views:
        volume.integrate(open3d_rgbd(view), intrinsic(view),
                         np.linalg.inv(view.T_world_optical))
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return volume, mesh


def integrate_persistent_tsdf(views: list[RgbdView], voxel_m: float = 0.1,
                              depth_max_m: float = 8.0) -> o3d.t.geometry.VoxelBlockGrid:
    """Построить сохраняемый Open3D tensor TSDF в локальной мировой системе.

    В отличие от legacy volume, VoxelBlockGrid поддерживает save/load NPZ.
    Веса, TSDF и цвет сохраняются вместе. Глубина float32 уже в метрах
    (`depth_scale=1`).
    """
    if not views or voxel_m <= 0 or depth_max_m <= 0:
        raise ValueError("Invalid TSDF input")
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)), voxel_size=voxel_m,
        block_resolution=16, block_count=2048,
        device=o3d.core.Device("CPU:0"))
    for view in views:
        depth = np.where(np.isfinite(view.depth_m) & (view.depth_m > 0),
                         view.depth_m, 0).astype(np.float32)
        image = o3d.t.geometry.Image(o3d.core.Tensor(depth))
        color = o3d.t.geometry.Image(o3d.core.Tensor(
            np.asarray(view.rgb, dtype=np.float32) / 255.0))
        camera = o3d.core.Tensor(view.K.astype(np.float64))
        extrinsic = o3d.core.Tensor(np.linalg.inv(view.T_world_optical).astype(np.float64))
        blocks = grid.compute_unique_block_coordinates(
            image, camera, extrinsic, depth_scale=1.0, depth_max=float(depth_max_m))
        grid.integrate(blocks, image, color, camera, extrinsic,
                       depth_scale=1.0, depth_max=float(depth_max_m))
    return grid


def render_cloud(cloud: o3d.geometry.PointCloud, K: np.ndarray,
                 T_world_optical: np.ndarray, width: int, height: int,
                 near_m: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Получить виртуальные RGB и Z-depth через z-buffer облака.

    Ближайшая по оптической Z точка выигрывает пиксель. Пустой пиксель
    остаётся NaN в depth и чёрным в RGB. Точечный рендер не заполняет
    промежутки между отсчётами и потому не заменяет mesh ray casting.
    """
    if width <= 0 or height <= 0 or near_m <= 0:
        raise ValueError("Invalid image dimensions or near plane")
    points = np.asarray(cloud.points)
    colors = np.asarray(cloud.colors)
    depth = np.full(width * height, np.nan, dtype=np.float32)
    rgb = np.zeros((width * height, 3), dtype=np.uint8)
    if not len(points):
        return rgb.reshape(height, width, 3), depth.reshape(height, width)
    camera = points @ np.linalg.inv(T_world_optical)[:3, :3].T + np.linalg.inv(T_world_optical)[:3, 3]
    z = camera[:, 2]
    uvh = camera @ K.T
    safe_z = np.where(z > near_m, z, 1)
    u = np.rint(uvh[:, 0] / safe_z).astype(int)
    v = np.rint(uvh[:, 1] / safe_z).astype(int)
    valid = (np.isfinite(camera).all(axis=1) & (z > near_m) &
             (u >= 0) & (u < width) & (v >= 0) & (v < height))
    pixel = v[valid] * width + u[valid]
    order = np.lexsort((z[valid], pixel))
    chosen_pixel, first = np.unique(pixel[order], return_index=True)
    chosen = np.flatnonzero(valid)[order[first]]
    depth[chosen_pixel] = z[chosen]
    if len(colors) == len(points):
        rgb[chosen_pixel] = np.clip(colors[chosen] * 255, 0, 255).astype(np.uint8)
    return rgb.reshape(height, width, 3), depth.reshape(height, width)


def render_mesh_depth(mesh: o3d.geometry.TriangleMesh, K: np.ndarray,
                      T_world_optical: np.ndarray, width: int, height: int) -> np.ndarray:
    """Получить плотную виртуальную Z-глубину Open3D ray casting.

    Треугольники задают окклюзию: ближайшее пересечение выигрывает луч.
    `t_hit` переводится в оптическую Z через компоненту направления луча.
    Пиксели без пересечения остаются NaN. Дырявый mesh не означает свободное
    пространство за дырой, поэтому отрицательное свидетельство ограничено.
    """
    if width <= 0 or height <= 0 or len(mesh.triangles) == 0:
        raise ValueError("Need a nonempty mesh and positive image dimensions")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(np.asarray(K, dtype=np.float64)),
        o3d.core.Tensor(np.linalg.inv(T_world_optical).astype(np.float64)),
        width, height)
    hits = scene.cast_rays(rays)["t_hit"].numpy()
    directions = rays.numpy()[..., 3:6]
    camera_z = directions @ T_world_optical[:3, 2]
    depth = hits * camera_z
    return np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)


def visible_surface_cells(cloud: o3d.geometry.PointCloud, view: RgbdView,
                          voxel_m: float = 0.1, tolerance_m: float = 0.15) -> set[tuple[int, int, int]]:
    """Определить видимые клетки поверхности сравнением Z с глубиной вида.

    Клетка считается подтверждённой, если проекция её точки попала в
    пиксель с измеренной глубиной и |Z_projected-Z_measured|≤tolerance_m.
    Это проверка окклюзии по датчику, а не предсказание неизвестной глубины.
    """
    if voxel_m <= 0 or tolerance_m < 0:
        raise ValueError("Invalid visibility resolution")
    points = np.asarray(cloud.points)
    if not len(points):
        return set()
    transform = np.linalg.inv(view.T_world_optical)
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    projected = camera @ view.K.T
    z = camera[:, 2]
    safe = np.where(z > 0, projected[:, 2], 1)
    u = np.rint(projected[:, 0] / safe).astype(int)
    v = np.rint(projected[:, 1] / safe).astype(int)
    height, width = view.depth_m.shape
    inside = (np.isfinite(camera).all(axis=1) & (z > 0) &
              (u >= 0) & (u < width) & (v >= 0) & (v < height))
    indices = np.flatnonzero(inside)
    measured = view.depth_m[v[indices], u[indices]]
    accepted = indices[np.isfinite(measured) &
                       (np.abs(z[indices] - measured) <= tolerance_m)]
    cells = np.floor(points[accepted] / voxel_m).astype(int)
    return {tuple(row) for row in cells}
