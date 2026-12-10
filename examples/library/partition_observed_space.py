"""Самостоятельное разбиение сохранённой карты без запуска Gazebo."""

from pathlib import Path
import numpy as np

from uirs.maps.free_space import FreeSpacePlan
from uirs.maps.place_partition import boundary_graph, clearance_partition


def main(path: Path) -> None:
    """Показать число областей и непроверенных контактов на своей карте."""
    with np.load(path, allow_pickle=False) as data:
        plan = FreeSpacePlan(float(data["resolution_m"]),
                             tuple(map(int, data["origin_xy_cell"])),
                             data["state"], data["admissible"])
    result = clearance_partition(plan, core_clearance_m=.75, min_core_cells=10)
    graph = boundary_graph(result.labels, plan.resolution_m)
    print(f"Областей: {graph.number_of_nodes()}, контактов: {graph.number_of_edges()}")
    print("Физическая проходимость контактов не проверена")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    main(parser.parse_args().plan)
