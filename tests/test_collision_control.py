"""Проверки чтения исходной collision-геометрии без Gazebo-сервера."""

from pathlib import Path

import open3d as o3d
import pytest

from uirs.maps.collision_control import (CollisionInstance, collision_surface_cells,
                                         instances_from_expanded_sdf)


@pytest.mark.parametrize("frame, link_pose", [
    ("", ""),
    ("<frame name='asset::__model__'><pose relative_to='__model__'>0 0 0 0 0 0</pose></frame>",
     "<pose relative_to='asset::__model__'>0 0 0 0 0 0</pose>"),
])
def test_sdf_model_pose_and_mesh_path(tmp_path: Path, frame: str, link_pose: str) -> None:
    """Поза модели и ссылка на mesh остаются разными входными данными."""
    sdf = tmp_path / "world.sdf"
    sdf.write_text(f"""<sdf><world><model name='box'><pose>1 2 0 0 0 0</pose>{frame}
      <link>{link_pose}<collision><geometry><mesh><uri>file://models/box/meshes/a.DAE</uri>
      <scale>2 1 1</scale></mesh></geometry></collision></link>
      </model></world></sdf>""")
    rows = instances_from_expanded_sdf(sdf, tmp_path)
    assert rows == [CollisionInstance("box", tmp_path / "models/box/meshes/a.DAE",
                                     (1., 2., 0., 0., 0., 0.), (2., 1., 1.))]


def test_unsupported_link_pose_fails_loudly(tmp_path: Path) -> None:
    """Скрытое преобразование звена нельзя молча потерять."""
    sdf = tmp_path / "world.sdf"
    sdf.write_text("""<sdf><world><model name='box'><link><pose>1 0 0 0 0 0</pose>
      <collision><geometry><mesh><uri>file://models/a.DAE</uri></mesh>
      </geometry></collision></link></model></world></sdf>""")
    with pytest.raises(ValueError, match="поза звена"):
        instances_from_expanded_sdf(sdf, tmp_path)


def test_world_translation_moves_collision_cells(tmp_path: Path) -> None:
    """Перенос на метр меняет XY-индекс вокселя на четыре при шаге 0,25 м."""
    model_dir = tmp_path / "models/box/meshes"
    model_dir.mkdir(parents=True)
    dae = model_dir / "a.DAE"
    dae.write_text("исходный меш существует")
    ply_dir = tmp_path / "ply"
    ply_dir.mkdir()
    mesh = o3d.geometry.TriangleMesh.create_box(width=.4, height=.4, depth=.4)
    mesh.translate((0, 0, .3))
    o3d.io.write_triangle_mesh(str(ply_dir / "box.ply"), mesh)
    origin = CollisionInstance("box", dae, (0., 0., 0., 0., 0., 0.), (1., 1., 1.))
    moved = CollisionInstance("box", dae, (1., 0., 0., 0., 0., 0.), (1., 1., 1.))
    first = collision_surface_cells([origin], ply_dir)
    second = collision_surface_cells([moved], ply_dir)
    assert first
    assert {x + 4 for x, _ in first} == {x for x, _ in second}


@pytest.mark.parametrize('content', [
    "<model name='parent'><pose>10 0 0 0 0 0</pose><model name='child'/></model>",
    "<model><pose relative_to='other'>0 0 0 0 0 0</pose></model>",
    "<model><pose>nan 0 0 0 0 0</pose></model>",
])
def test_unsupported_frames_and_nonfinite_pose_rejected(tmp_path, content):
    """Нельзя терять родительский перенос или молча принимать NaN-позу."""
    sdf = tmp_path / 'world.sdf'
    sdf.write_text('<sdf><world>' + content + '</world></sdf>')
    with pytest.raises(ValueError):
        instances_from_expanded_sdf(sdf, tmp_path)
