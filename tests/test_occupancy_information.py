"""Контракт первого неизвестного вокселя при планировании камеры."""

import numpy as np

from uirs.maps.occupancy import OccupancyGrid
from uirs.research.occupancy_information import first_unknown_cells


def test_first_unknown_after_free_cell():
    """Известное свободное начало луча не считается информационным выигрышем."""
    grid = OccupancyGrid(1.0, set(), {(0, 0, 1)})
    cells = first_unknown_cells(grid, np.eye(3), np.eye(4), 1, 1,
                                pixel_stride=1, max_range_m=3)
    assert (0, 0, 2) in cells
    assert (0, 0, 1) not in cells
