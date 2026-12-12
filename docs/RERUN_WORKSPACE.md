# Rerun для визуальной локализации

```bash
uv venv --python 3.12 .lab/envs/rerun
uv pip install --python .lab/envs/rerun/bin/python -r configs/visualization/rerun-requirements.txt
.lab/envs/rerun/bin/python scripts/lab_rerun.py
.lab/envs/rerun/bin/rerun .lab/rerun/small-house.rrd
```

Команды запускаются из корня репозитория. Архив поставляет RGB и сохранённые
измерения из коммита `6ea85fe`. Для этого просмотра достаточно Python и
Rerun. Если графический драйвер не выбирается автоматически, на
проверенной Ubuntu работал запуск с `--renderer vulkan`.

## Small House

| Вкладка | Данные |
|---|---|
| Replay | План в метрах, физический маршрут, RGB запроса, четыре кандидата XFeat и число инлайеров |
| Map layers | Отдельные виды плана, ground truth, визуального сходства, эталонных камер и графа перекрытия |
| Local 3D geometry | Точки в оптической системе эталона и фрустум запроса при наличии решения PnP |
| Reference images by place | 8 эталонных кадров на каждое из четырёх мест. Отдельный фрустум в 3D также связан со своим RGB |
| History | Веса фильтра, cosine и порог отказа, задержки поиска и геометрической проверки |

Внизу штатная шкала Rerun. `elapsed` даёт время в секундах, `frame` —
индекс 0–153. Ранги переключаются вкладками. В дереве Blueprint можно
включать и скрывать сущности, в том числе `inliers` и `outliers`.
Виды с RGB располагают запрос слева, эталон справа. Оранжевые линии
соответствуют парам вне консенсуса PnP. Траектория оценённых мест
прерывается при отказе. Ground truth включается отдельной вкладкой и
вычисление локализации при экспорте не запускается.

Фон плана взят из `free_space2d.npz` обзора 32 исходных RGB-D эталонов.
Шаг 0,25 м, начало сетки в ячейках `(-39,-24)`. Светлый цвет означает
наблюдаемое свободное пространство, серый — наблюдаемое препятствие,
белый — неизвестную область. Контуры размеченных мест и подтверждённые
рёбра хранятся отдельно. Положение фрустумов эталонов соответствует
калиброванной съёмке с высоты 1,1 м и pitch 0,1 рад. Источник сетки
описан в ревизии, алгоритм локализации не получает её при этой операции.
[Источник данных](REVISION_CHECKPOINT_2026-12-10.md)

## Решения из авторских реализаций

- LiteVLoc, ревизия `97b1a98a442a493c841a4a4effaa5c278575e14a`.
  Изучены `run_vloc_offline_rerun.sh`, инструкция и `utils_rerun.py`.
  Переиспользован способ представления данных в Rerun: статические
  эталонные камеры с позой, калибровкой и дочерним RGB, отдельные GT и
  оценки, синхронные панели RGB и пар соответствий. Существующий helper
  рисует до 20 пар в растр и требует одинаковой высоты изображений.
  Здесь запрос 640×480 и эталон 320×240, поэтому пары передаются
  штатными примитивами Rerun поверх подогнанных изображений. Это даёт
  переключение инлайеров и аутлайеров через дерево.
  [Инструкция LiteVLoc](https://github.com/RPL-CS-UCL/litevloc_code/blob/97b1a98a442a493c841a4a4effaa5c278575e14a/docs/instruction_vloc_data.md) ·
  [Авторский адаптер](https://github.com/RPL-CS-UCL/litevloc_code/blob/97b1a98a442a493c841a4a4effaa5c278575e14a/python/utils/utils_rerun.py)
- OpenNavMap, ревизия `66a106832b121834662550a650389712f40aebde`.
  `map_rerun_viz.py` визуализирует фрустумы и раздельные графы
  `covis`, `odom`, `trav` по времени ключевых кадров.
  `map_merge_rerun_writer.py` показывает отдельные панели карты,
  свидетельств и этапа слияния. В Small House карта фиксирована, а
  обновляемые сущности приходят по времени запросов. Переиспользована
  эта организация слоёв и панелей через готовый Blueprint.
  [Авторский просмотр карты](https://github.com/RPL-CS-UCL/OpenNavMap/blob/66a106832b121834662550a650389712f40aebde/python/visualization/map_rerun_viz.py) ·
  [Авторский просмотр слияния](https://github.com/RPL-CS-UCL/OpenNavMap/blob/66a106832b121834662550a650389712f40aebde/python/visualization/map_merge_rerun_writer.py)
- В репозитории LiteVLoc на исследованной ревизии отсутствует файл лицензии.
  Исходник в проект не перенесён. Код OpenNavMap доступен под Apache‑2.0,
  но его форматы ключевых кадров и событий слияния в replay отсутствуют.
  Вместо конвертации 154 кадров в эти форматы адаптер передаёт их напрямую
  в схемы данных Rerun. Шкала, фильтры, выбор, камера и все панели — SDK.
  [Документация Rerun](https://rerun.io/docs/reference/sdk-operating-modes)

## Оригинальная Dust II

[Пилот Blender RGB-D](DUST2_ORIGINAL_PILOT.md) включает два проезда,
камеры, диагностические слои и сравнение повторных визитов по времени.

## Dust II A

[Векторная фигура PDF](lab_evidence/rerun/dust2-a-plan.pdf) ·
[Редактируемый SVG](lab_evidence/rerun/dust2-a-plan.svg) ·
[Координаты и подписи](../configs/visualization/dust2-a-callouts.json)

Это существующая фанатская модель сектора A от StarKnightt. Участки B,
Mid и тоннели отсутствуют. План построен ортографической проекцией
геометрии импорта, а профиль рампы снят с маркеров модели. Фигура шириной
7,16″ содержит две панели, единицы и легенду с различимыми типами линий.
Подписи включают Long Doors, Long A, Long Corner, A Car, Pit, Catwalk,
A Short, Short Stairs, A Site, Default, Goose, Ninja, A Ramp, CT Spawn.
Маркер Long Doors взят из центра проёма модели. Остальные подписи
привязаны к маркерам автора. Применяется масштаб 1:1, начало в A Site,
Z вверх. Рампа имеет горизонтальный пробег 14 м и перепад 3,5 м.
Фигура показывает кандидатные проходы, лестницу и позиции пилотной съёмки. Ни один
переход в этой сцене пока не сертифицирован для youBot.
[Модель и генератор](https://github.com/StarKnightt/counter-strike-in-browser/blob/190a277555ff6a1b7112090fc0a2db3189006db8/tools/build_map.py) ·
[Названия](https://totalcsgo.com/callouts/dust2) ·
[Рекомендации IEEE для графики](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/)

Фигура использует COLLADA. Rerun показывает текстурированную модель
и места трёх пилотных съёмок.
Для совместимости glTF-просмотра Rerun текстуры WebP преобразуются в
PNG или JPEG и ограничиваются размером 1024 px. Это локальная адаптация
отображения. Координаты, индексы и UV геометрии берутся из исходного GLB.
Старые RGB-D кадры исключены: при просмотре видны искажённые треугольники.
Загрузчик COLLADA в Gazebo Classic считает шаг индексов по семантикам.
Исправленный импорт назначает отдельные смещения позиции, нормали и UV.
Число треугольников и индексы проверены на всех 35 сетках. Для проверки
камеры нужен повторный запуск Gazebo. В текущем сеансе Podman не запустился
с ошибкой `newuidmap: Operation not permitted`.
[Загрузчик Gazebo Classic](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/gazebo/common/ColladaLoader.cc#L1880-L1992)

```bash
# Если локального исходника ещё нет, получить только закреплённый GLB (33,8 MB).
mkdir -p .lab/dust2/source
curl -fL 'https://raw.githubusercontent.com/StarKnightt/counter-strike-in-browser/190a277555ff6a1b7112090fc0a2db3189006db8/public/models/dust2_a.webp.glb' \
  -o .lab/dust2/source/dust2_a.webp.glb

# Повторное построение фигуры требует collada, matplotlib, shapely и Pillow.
# В существующей среде для этого используются scene-geometry и cpu-geometry.
.lab/envs/scene-geometry/bin/python scripts/lab_import_dust2_a.py \
  .lab/dust2/source/dust2_a.webp.glb .lab/dust2/import-local
PYTHONPATH=.lab/envs/cpu-geometry/lib/python3.12/site-packages \
  .lab/envs/scene-geometry/bin/python scripts/lab_dust2_figure.py .lab/dust2/import-local

# Для просмотра геометрии и подписей запись камеры необязательна.
.lab/envs/rerun/bin/python scripts/lab_rerun_dust2.py .lab/dust2/source/dust2_a.webp.glb
.lab/envs/rerun/bin/rerun .lab/rerun/dust2-a.rrd
```

После повторной съёмки добавить `--capture .lab/dust2/capture-indexed`
к экспорту. Использовать `camera.json` исправленного импорта и
штатный запуск Gazebo. Адаптер проверяет происхождение записи. Для
Dust II пока нет последовательности локализации и оценки распознавания мест.
[Команда повторной съёмки](REPLAY_METHODS_AND_SCENE.md#импорт-фанатского-фрагмента-11-декабря-2026-г)
