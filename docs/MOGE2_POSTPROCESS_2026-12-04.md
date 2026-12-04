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

## Прямая проверка авторского solver

Исходник MoGe зафиксирован в `.lab/sources/MoGe` на коммите
`74fbce054ebed49800de42d0ad0e83495065719a`. Исправлен выбор nearest
отсчётов 64×64: PyTorch берёт `floor(i·input/output)`. Пример
`examples/library/check_moge_author_solver.py` выполняет **неизменённую**
функцию `solve_optimal_focal_shift` из официального исходника на тех же
отсчётах, что наш solver. Для восьми raw-карт максимальная разница f
составила **2,26·10⁻⁷**, сдвига Z — **9,55·10⁻⁹**. Числа сохранены в
`lab_evidence/2026-12-04/moge2-onnx/author-solver-parity.json`.

Это подтверждает именно шаг оптимизации focal/shift при одинаковом
downsampling. Полный `infer()` и точность метрического масштаба пока не
подтверждены. Повторная оценка глубины после исправления дала медиану
медианных ошибок **0,877 м**; отрицательный вывод сохраняется.

Дополнительно `examples/library/check_moge_author_projection.py` напрямую
вызывает **официальные** `recover_focal_shift` и `utils3d_moge.pt` на тех же
восьми raw-картах. Максимальные разницы: f **1,93·10⁻⁷**, shift
**2,95·10⁻⁹**, нормализованной K **2,25·10⁻⁷**, глубины **0 м**,
XYZ **2,04·10⁻⁶ м**. Результат:
`lab_evidence/2026-12-04/moge2-onnx/author-projection-parity.json`.
Вызов использует CPU PyTorch из `.lab/envs/local-matching`, SciPy из
`.lab/envs/cpu-geometry` и исходники в `.lab/sources/` без установки
в работающие окружения:

```bash
PYTHONPATH=.lab/envs/cpu-geometry/lib/python3.12/site-packages:.lab/sources/utils3d-moge:.lab/sources/MoGe \
  .lab/envs/local-matching/bin/python examples/library/check_moge_author_projection.py
```

Таким образом, паритет **постобработки сохранённого raw forward** подтверждён
до погрешности float32. Отдельно остаются проверка ONNX raw forward против
PyTorch `forward()` и исследование причины ошибки метрической глубины.
