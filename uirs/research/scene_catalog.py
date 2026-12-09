"""Проверка локальных ресурсов исходных миров Gazebo без подмены материалов."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re


MESH_SUFFIXES = {".dae", ".obj", ".stl", ".mesh"}
TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tga", ".bmp"}
BUILTIN_MODELS = {"sun", "ground_plane"}


def model_index(roots: list[Path]) -> dict[str, Path]:
    """Сопоставить имена `model://` исходным каталогам без копирования.

    Корни задаются в порядке приоритета. Дубликат имени между корнями
    должен быть разрешён явно: иначе Gazebo может показать чужую модель.
    """
    result: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for directory in root.iterdir():
            if directory.is_dir() and (directory / "model.sdf").is_file():
                if directory.name in result and result[directory.name] != directory:
                    raise ValueError(f"Два разных источника модели {directory.name}")
                result[directory.name] = directory
    return result


def collada_texture_references(mesh: Path) -> list[str]:
    """Найти внешние изображения DAE; внутренние идентификаторы не являются путями."""
    text = mesh.read_text(errors="replace")
    return re.findall(r"<init_from>\s*([^<]+?)\s*</init_from>", text)


def missing_collada_textures(mesh: Path) -> list[str]:
    """Проверить изображения относительно каталога исходного DAE без подмены."""
    missing = []
    for reference in collada_texture_references(mesh):
        reference = reference.strip().removeprefix("file://")
        if not reference.lower().endswith(tuple(TEXTURE_SUFFIXES)):
            continue
        if not (mesh.parent / reference).is_file():
            missing.append(reference)
    return missing


def audit_sdf_assets(world: Path, roots: list[Path]) -> dict:
    """Проверить `model://` мира и достижимых model.sdf, подсчитать ресурсы.

    Проверяются существование моделей и прямые ссылки на их файлы.
    Текстуры внутри Ogre-скриптов, динамические плагины и физическая
    проходимость требуют отдельных проверок Gazebo и съёмкой.
    """
    if not world.is_file():
        raise FileNotFoundError(world)
    index = model_index(roots)
    queue = [world]
    seen: set[Path] = set()
    used_models: set[str] = set()
    missing: set[str] = set()
    file_uris: set[str] = set()
    used_meshes: set[Path] = set()
    while queue:
        source = queue.pop()
        if source in seen:
            continue
        seen.add(source)
        text = source.read_text(errors="replace")
        for uri in re.findall(r"model://([^\s<\"']+)", text):
            name, _, subpath = uri.partition("/")
            if name in BUILTIN_MODELS:
                continue
            directory = index.get(name)
            if directory is None:
                missing.add("model://" + name)
                continue
            used_models.add(name)
            if subpath:
                asset = directory / subpath
                if not asset.exists():
                    missing.add("model://" + uri)
                elif asset.suffix.lower() == ".dae":
                    used_meshes.add(asset)
            else:
                queue.append(directory / "model.sdf")
        file_uris.update(re.findall(r"file://([^\s<\"']+)", text))
    suffixes = Counter(path.suffix.lower() for root in roots for path in root.rglob("*")
                       if path.is_file())
    missing_textures = {str(mesh): missing_collada_textures(mesh)
                        for mesh in sorted(used_meshes)}
    missing_textures = {mesh: refs for mesh, refs in missing_textures.items() if refs}
    return {"world": str(world), "world_bytes": world.stat().st_size,
            "available_models": len(index), "referenced_models": len(used_models),
            "missing_model_or_asset_uris": sorted(missing),
            "file_uris_requiring_gazebo_resolution": sorted(file_uris),
            "mesh_files": sum(suffixes[s] for s in MESH_SUFFIXES),
            "texture_files": sum(suffixes[s] for s in TEXTURE_SUFFIXES),
            "referenced_collada_files": len(used_meshes),
            "missing_collada_textures": missing_textures,
            "scanned_sdf_files": len(seen)}


def audit_clearpath_geometry(source: Path, geometry: Path) -> dict:
    """Проверить mesh-ссылки package:// в исходной office URDF/xacro."""
    if not geometry.is_file():
        raise FileNotFoundError(geometry)
    names = re.findall(r"package://cpr_office_gazebo/([^\"< ]+)", geometry.read_text())
    missing = sorted({name for name in names if not (source / "cpr_office_gazebo" / name).is_file()})
    meshes = sorted(set(names))
    collada_missing = {
        name: missing_collada_textures(source / "cpr_office_gazebo" / name)
        for name in meshes if name.lower().endswith(".dae") and name not in missing
    }
    return {"geometry": str(geometry), "mesh_files": len(meshes),
            "texture_files": len(list((source / "cpr_office_gazebo").rglob("*.png"))) +
                             len(list((source / "cpr_office_gazebo").rglob("*.jpg"))),
            "missing_package_meshes": missing,
            "missing_collada_textures": {name: refs for name, refs in collada_missing.items() if refs}}
