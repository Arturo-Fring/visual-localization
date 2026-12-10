"""Самостоятельное сопоставление RGB-признака с памятью перехода."""

from pathlib import Path
import argparse

import numpy as np

from uirs.maps.topometric_route import TopometricRoute


def load_route(path: Path) -> TopometricRoute:
    """Загрузить компактную память маршрута из сохранённого NPZ."""
    with np.load(path, allow_pickle=False) as data:
        return TopometricRoute(tuple(data["node_ids"].tolist()),
                               data["node_s_m"],
                               tuple(data["observation_ids"].tolist()),
                               data["observation_s_m"], data["descriptors"])


def main(path: Path, query_descriptor: Path) -> None:
    """Показать ближайший эталон, направленное ребро и долю его длины."""
    route = load_route(path)
    query = np.load(query_descriptor, allow_pickle=False)
    if query.ndim == 2:
        query = query[0]
    result = route.match(query)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route_memory", type=Path)
    parser.add_argument("query_descriptor", type=Path)
    args = parser.parse_args()
    main(args.route_memory, args.query_descriptor)
