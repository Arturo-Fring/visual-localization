# RGB-D представления Small House: CPU-пилот

Запуск из корня проекта:

```bash
PYTHONPATH=.lab/envs/test-tools/lib/python3.12/site-packages .lab/envs/cpu-geometry/bin/python -m pytest -q tests/test_rgbd_representations.py
MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/cpu-geometry/bin/python examples/library/build_rgbd_maps.py
```

Использованы 8 сохранённых RGB-D видов сетки Small House, ещё один вид
`grid_h0_r1_c1` отложен для проверки виртуального вида. Для слияния
использованы **истинные T_world_optical из симулятора**, явно помеченный
режим идеальной одометрии; это не оценка RGB-only реконструкции. Никаких
новых запусков Gazebo или GPU не было. Исходные кадры не копируются в Git:
`observation-bank.json` со ссылками и SHA, облако PLY, occupancy NPZ,
tensor TSDF NPZ и mesh PLY сохраняются локально в
`.lab/results/spatial-map-pilot-2026-12-04/`. Скрипт проверяет чтение
каждого формата после записи. Компактные числа и рисунок находятся в
`docs/lab_evidence/2026-12-04/spatial-map/`.

## Представления и результат

| Представление | Содержание | Размер файла | Итог |
|---|---|---:|---:|
| RGB-D банк | ID, пути, SHA исходных наблюдений | ссылки | 8 кадров без копирования данных |
| Разреженное слитое облако | Open3D voxel downsampling 0,08 м | 173 КБ | 6383 точки |
| Occupancy 3D | 0,2 м; конечные попадания и свободные клетки вдоль наблюдённых лучей | 9,5 КБ | 830 занятых, 3491 свободная |
| TSDF | Open3D `VoxelBlockGrid`, воксель 0,12 м, сохранены расстояние, вес, цвет | 3,85 МБ | 47 активных блоков |
| Mesh | Изоповерхность TSDF с порогом веса 1 | 152 КБ | 2090 вершин, 3471 треугольник |

На отложенной камере точечный z-buffer заполнил только 4,4% пикселей;
ray casting mesh заполнил 56,5%. На пересечении с валидной глубиной
средняя абсолютная ошибка составила соответственно 0,662 и 0,157 м,
**на разных множествах пикселей**. Это сравнение способов рендеринга,
не честная оценка качества полного помещения. Дырки mesh остаются
неизвестными, а не автоматически свободными. Занятые воксели не означают
непроходимость для корпуса робота без модели высоты и зазора.

Публичные функции: `RgbdView`, `point_cloud`, `merge_clouds`,
`integrate_persistent_tsdf`, `render_cloud`, `render_mesh_depth`,
`visible_surface_cells`, `build_occupancy`. Они находятся в
`uirs/maps/rgbd_surfaces.py` и `uirs/maps/occupancy.py`; входы имеют
явные K, Z-depth в метрах и T_world_optical. Синтетические проверки
покрывают масштаб, проекцию, окклюзию, mesh ray casting, TSDF и
сохранение/загрузку occupancy.

![План и виртуальные виды](lab_evidence/2026-12-04/spatial-map/spatial-map-and-render.png)
