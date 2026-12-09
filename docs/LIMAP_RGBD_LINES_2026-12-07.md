# LIMAP core и RGB-D линии Small House

[Официальный LIMAP](https://github.com/cvg/limap) версии 2.0.0 установлен
как wheel `pylimap` в отдельное `.lab/envs/limap-cpu` (BSD-3-Clause).
Проверены импорт ядра и реальные классы `Line2d`/`Line3d` на четырёх
сохранённых RGB-D наблюдениях. Публикуемый wheel — core only:
полная image-to-reconstruction цепочка требует hloc и дополнительных
детекторов/матчеров; её работоспособность пока не заявляется.

`uirs/geometry/rgbd_lines.py` использует OpenCV LSD для 2D-сегментов.
Глубина сенсора — оптическая Z в метрах; каждая точка поднимается по
`X = Z K⁻¹ [u,v,1]ᵀ` в локальную оптическую систему камеры. Глубина
концов берётся медианой окрестности 3×3. Сегмент принимается, если пять
проб вдоль него имеют валидную глубину и относительный разброс не выше
20%. Отрезки короче 20 px исключаются. Это подъём по **истинной RGB-D
глубине**, а не многовидовая триангуляция или RGB-only SfM.

| Вид | LSD | Короткие | Недопустимая глубина | Принятые | Медиана 3D длины, м |
|---|---:|---:|---:|---:|---:|
| h0_r0_c0 | 136 | 68 | 22 | 46 | 0,399 |
| h0_r0_c1 | 117 | 60 | 16 | 41 | 0,495 |
| h0_r1_c0 | 112 | 58 | 15 | 39 | 0,427 |
| h1_r2_c3 | 77 | 39 | 10 | 28 | 0,355 |

Максимальные длины 4,2–5,1 м требуют ручной проверки: даже пять
согласованных depth-проб не доказывают, что линия принадлежит одной
физической поверхности. Отрезки разных кадров хранятся в **разных**
системах камеры; объединение в карту без поз и межвидовых соответствий
не проводилось. Этот пилот даёт геометрические примитивы для будущего
C4, но ещё не сравнивает pose points против points+lines.

`examples/library/limap_rgbd_lines.py` принимает свои каталоги видов
`rgb.png`/`depth_m.npy`, JSON с матрицей K, сохраняет `uv` и
`xyz_camera_m` в NPZ, визуализации и отчёт. Пример:

```bash
PYTHONPATH=. .lab/envs/limap-cpu/bin/python \
  examples/library/limap_rgbd_lines.py \
  --camera path/to/camera.json --output /tmp/limap-lines \
  path/to/view1 path/to/view2
```

Четырёхвидовой результат — `docs/lab_evidence/2026-12-07/limap-rgbd-lines/`.

## Новый стенд Loop House, 2026-12-09

Тот же установленный LIMAP core и тот же OpenCV LSD применены к пяти
сохранённым RGB-D видам новой сцены при одинаковой калибровке K.
Выходы `uv` и `xyz_camera_m` в NPZ, RGB-превью и
[отчёт](lab_evidence/2026-12-09/loop-house-limap-lines/report.json)
сохранены отдельно. GT-позы для подъёма линий не использовались.

| Вид | RGB std | LSD | Принятые 3D линии | Медиана длины, м |
|---|---:|---:|---:|---:|
| reference_000 | 50,0 | 43 | 19 | 0,476 |
| reference_005 | 44,9 | 39 | 13 | 0,618 |
| development_005 | 6,5 | 0 | 0 | — |
| development_023 | 0,8 | 0 | 0 | — |
| development_024 | 79,2 | 46 | 21 | 0,552 |

Два низкотекстурных кадра, ошибочные у всех четырёх VPR-моделей,
не дали ни одной 2D-линии. Поэтому геометрическая проверка по линиям
не восстановит их без другого сигнала или отказа от решения. В трёх
остальных кадрах есть 13–21 локальная 3D-линия; это подтверждает
наличие линейных примитивов в Loop House, но не полноценное
сопоставление линий между кадрами и не оценку позы. Длинные сегменты
до 2,34 м остаются кандидатом на ложное объединение поверхностей.

```bash
PYTHONPATH=. .lab/envs/limap-cpu/bin/python examples/library/limap_rgbd_lines.py \
  --camera .lab/queue/loop-house-reference-rgbd/attempt-1796623416575162926/capture/camera.json \
  --output .lab/results/loop-house-limap-lines-2026-12-09 \
  .lab/queue/loop-house-reference-rgbd/attempt-1796623416575162926/capture/views/reference_000 \
  .lab/queue/loop-house-reference-rgbd/attempt-1796623416575162926/capture/views/reference_005 \
  .lab/queue/loop-house-development-rgbd/attempt-1796623453355784792/capture/views/development_005 \
  .lab/queue/loop-house-development-rgbd/attempt-1796623453355784792/capture/views/development_023 \
  .lab/queue/loop-house-development-rgbd/attempt-1796623453355784792/capture/views/development_024
```
