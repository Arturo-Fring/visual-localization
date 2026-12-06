"""Проверка различения метрической и неметрической ошибки глубины."""

import numpy as np

from examples.library.compare_saved_depth_sources import depth_metrics


def test_nonmetric_depth_never_reports_metric_error() -> None:
    """Подгонка масштаба по GT допустима лишь как отдельная оценка."""
    model = np.array([[1., 2.], [3., 4.]])
    sensor = 3. * model
    result = depth_metrics(model, sensor, metric=False)
    assert result["median_abs_depth_m"] is None
    assert np.isclose(result["oracle_scale_only_for_evaluation"], 3.)
    assert result["oracle_scaled_median_abs_m"] == 0.
