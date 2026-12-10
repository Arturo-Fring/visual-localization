"""Самостоятельная проверка исходных Gazebo collision-мешей без симуляции."""

from pathlib import Path
import sys

from uirs.maps.collision_control import (collision_surface_cells,
                                         instances_from_expanded_sdf)


def main(sdf: Path, source_root: Path, ply_dir: Path) -> None:
    """Показать полноту ресурсов и число поверхностных XY-клеток."""
    instances = instances_from_expanded_sdf(sdf, source_root)
    missing = [item.mesh_path for item in instances if not item.mesh_path.exists()]
    cells = collision_surface_cells(instances, ply_dir, voxel_m=.25,
                                    z_min_m=.05, z_max_m=1.4)
    print(f"Экземпляров: {len(instances)}, отсутствующих URI: {len(missing)}")
    print(f"Поверхностных XY-клеток: {len(cells)}")
    for path in missing:
        print(f"Отсутствует: {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
