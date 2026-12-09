"""Проверки разрешения ресурсов Gazebo без сетевого обращения."""

from pathlib import Path

import pytest

from uirs.research.scene_catalog import audit_sdf_assets, model_index


def test_missing_model_and_mesh_reported(tmp_path: Path) -> None:
    """Нельзя считать мир полным, если отсутствует исходный mesh."""
    root = tmp_path / "models"
    model = root / "chair"
    model.mkdir(parents=True)
    (model / "model.sdf").write_text("<sdf><model><uri>model://chair/meshes/a.dae</uri></model></sdf>")
    world = tmp_path / "world.world"
    world.write_text("<sdf><world><uri>model://chair</uri><uri>model://table</uri></world></sdf>")
    report = audit_sdf_assets(world, [root])
    assert report["missing_model_or_asset_uris"] == ["model://chair/meshes/a.dae", "model://table"]


def test_duplicate_model_names_rejected(tmp_path: Path) -> None:
    """Приоритет разных одноимённых моделей нельзя выбирать неявно."""
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        model = root / "chair"
        model.mkdir(parents=True)
        (model / "model.sdf").write_text("<sdf/>")
    with pytest.raises(ValueError, match="Два разных"):
        model_index(roots)


def test_missing_collada_texture_reported(tmp_path: Path) -> None:
    """Проверка SDF должна доходить до изображений в визуальном DAE."""
    root = tmp_path / "models"
    model = root / "chair"
    mesh = model / "meshes/chair.dae"
    mesh.parent.mkdir(parents=True)
    mesh.write_text("<COLLADA><init_from>../materials/wood.png</init_from></COLLADA>")
    (model / "model.sdf").write_text(
        "<sdf><model><uri>model://chair/meshes/chair.dae</uri></model></sdf>"
    )
    world = tmp_path / "world.world"
    world.write_text("<sdf><world><include><uri>model://chair</uri></include></world></sdf>")
    report = audit_sdf_assets(world, [root])
    assert report["missing_collada_textures"][str(mesh)] == ["../materials/wood.png"]
    (model / "materials/wood.png").parent.mkdir()
    (model / "materials/wood.png").write_bytes(b"not a real png")
    assert audit_sdf_assets(world, [root])["missing_collada_textures"] == {}
