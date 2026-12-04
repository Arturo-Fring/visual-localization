# Восстановление геометрии MoGe-2 ONNX на сохранённых выходах

`uirs.geometry.moge_postprocess` повторяет последовательность официального
`MoGeModel.infer()`: по raw pointmap оцениваются фокусное расстояние и сдвиг
Z из `f·(x,y)/(z+shift)≈(u,v)`; затем строится pinhole K, глубина
перепроецируется в оптические 3D-точки и умножается на предсказанный
`metric_scale`. Маска применяется после восстановления положительной Z.
Фокус задан относительно половины диагонали. Использована сетка ближайших
64×64 отсчётов и нелинейный least squares, как в
[исходнике автора](https://github.com/microsoft/MoGe/blob/main/moge/utils/geometry_torch.py).
Последовательность операций сверена с
[официальным `infer()`](https://github.com/microsoft/MoGe/blob/main/moge/model/v2.py).

```bash
PYTHONPATH=.lab/envs/test-tools/lib/python3.12/site-packages .lab/envs/cpu-geometry/bin/python -m pytest -q tests/test_moge_postprocess.py
.lab/envs/cpu-geometry/bin/python examples/library/evaluate_moge_geometry.py
```

Синтетический тест восстанавливает известные f, shift и метрическую
плоскость. На восьми ранее сохранённых выходах Small House медиана
медианных по виду абсолютных ошибок Z — **0,875 м**; по видам диапазон
**0,146–2,094 м**. Это отрицательный результат по точности для данного
уменьшенного входа 224×168, 256 токенов и одной сцены. Подробные значения:
`lab_evidence/2026-12-04/moge2-onnx/metric-postprocess.json`.

Численное сравнение с PyTorch `infer()` на том же сыром тензоре пока не
выполнено: изолированное окружение содержит ONNX Runtime, но не полный
оригинальный стек MoGe. Поэтому совпадение реализации с авторской до
машинной точности **не доказано**. Перед использованием depth в TSDF нужно
проверить этот паритет, влияние токенов/разрешения и калибровку камеры.
