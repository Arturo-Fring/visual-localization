"""Проверки контрактов облака, TSDF, видимости и occupancy на синтетике."""

import numpy as np
import open3d as o3d

from uirs.maps.rgbd_surfaces import RgbdView, point_cloud, render_cloud, render_mesh_depth, visible_surface_cells, integrate_tsdf, integrate_persistent_tsdf
from uirs.maps.occupancy import build_occupancy, OccupancyGrid


def small_view() -> RgbdView:
    """Создать фронтальную плоскость Z=2 м размером 20×20 пикселей."""
    k = np.array([[30., 0, 9.5], [0, 30., 9.5], [0, 0, 1]])
    return RgbdView("plane", np.full((20, 20, 3), [120, 80, 40], dtype=np.uint8),
                    np.full((20, 20), 2., dtype=np.float32), k, np.eye(4))


def test_point_cloud_projection_and_occlusion():
    """Проверить масштаб, цвет и отказ видимости за ближней поверхностью."""
    view = small_view()
    cloud = point_cloud(view)
    assert len(cloud.points) == 400
    assert np.allclose(np.asarray(cloud.points)[:, 2], 2.)
    rgb, depth = render_cloud(cloud, view.K, view.T_world_optical, 20, 20)
    assert np.isfinite(depth).sum() == 400
    assert np.allclose(depth[np.isfinite(depth)], 2.)
    assert np.all(rgb[10, 10] == [120, 80, 40])
    assert visible_surface_cells(cloud, view)
    nearer = RgbdView(view.name, view.rgb, np.full((20, 20), 1., dtype=np.float32),
                      view.K, view.T_world_optical)
    assert not visible_surface_cells(cloud, nearer, tolerance_m=.1)


def test_occupancy_round_trip(tmp_path):
    """Свободные клетки луча не включают конечную занятую клетку."""
    grid = build_occupancy([small_view()], voxel_m=.25, stride=5)
    assert grid.occupied and grid.free and not grid.occupied & grid.free
    path = tmp_path / "grid.npz"
    grid.save(path)
    loaded = OccupancyGrid.load(path)
    assert loaded.voxel_m == grid.voxel_m
    assert loaded.occupied == grid.occupied and loaded.free == grid.free


def test_open3d_tsdf_extracts_surface():
    """Готовый интегратор Open3D создаёт mesh из метрических наблюдений."""
    _, mesh = integrate_tsdf([small_view(), small_view()], voxel_m=.1,
                             truncation_m=.3)
    assert isinstance(mesh, o3d.geometry.TriangleMesh)
    assert len(mesh.vertices) > 0 and len(mesh.triangles) > 0


def test_persistent_tsdf_round_trip(tmp_path):
    """Сохраняемый tensor TSDF восстанавливает поверхность после загрузки."""
    grid = integrate_persistent_tsdf([small_view()], voxel_m=.1, depth_max_m=3)
    path = tmp_path / "tsdf.npz"
    grid.save(str(path))
    loaded = o3d.t.geometry.VoxelBlockGrid.load(str(path))
    assert len(loaded.extract_triangle_mesh(weight_threshold=.5).vertex.positions) > 0


def test_mesh_ray_cast_returns_optical_z():
    """Луч в центр плоскости возвращает Z=2 м при ненулевом угле обзора."""
    view = small_view()
    mesh = o3d.geometry.TriangleMesh.create_box(width=2, height=2, depth=.1)
    mesh.translate((-1, -1, 2))
    depth = render_mesh_depth(mesh, view.K, view.T_world_optical, 20, 20)
    assert np.isclose(depth[10, 10], 2., atol=.02)
    assert np.isfinite(depth).sum() > 200
