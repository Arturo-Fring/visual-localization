# Depth Anything 3 Small: локальный CPU-пилот

Официальные исходники находятся в `.lab/sources/depth-anything-3`, веса — в `.lab/downloads/depth-anything-3-small`; обе папки исключены из Git. Отдельное окружение `.lab/envs/da3-small-cpu` использует Python 3.12, PyTorch CPU и NumPy 1.26.4. Авторский импорт требует также `addict`, хотя его нет в опубликованном `requirements.txt`; ветка Gaussian Splatting без `gsplat` выдаёт предупреждение, но обычный inference работает.

Самостоятельный запуск на одном или двух RGB:

```bash
MPLCONFIGDIR=/tmp/uirs-da3-mpl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout 90s .lab/envs/da3-small-cpu/bin/python \
  examples/library/depth_anything_3_cpu.py .lab/results/da3-my-views.npz \
  /absolute/path/to/first.png /absolute/path/to/second.png --resolution 224
```

Импортируемый компонент: `uirs.models.depth_anything_3.DepthAnything3Small`. На двух кадрах Small House сохранены `depth` и `conf` размера `2×168×224`, оценки `extrinsics` размера `2×3×4`, `intrinsics` размера `2×3×3`, обработанные RGB и `is_metric=0`. Все численные массивы конечны. Полный NPZ остаётся в `.lab/results/da3-small-two-frames.npz`; компактные сведения и изображения находятся в `docs/lab_evidence/2026-12-06/`.

`is_metric=0`: глубину и перенос нельзя интерпретировать в метрах. Авторский `OutputProcessor` использует `getattr` на `AddictDict`; отсутствующий флаг возвращается пустым словарём, который адаптер явно трактует как ноль. Соглашение о направлении преобразования камер, качество глубины и согласование масштаба пока не проверены. Выводы этого пилота означают функциональный двухкадровый запуск, а не сравнительный эксперимент.
