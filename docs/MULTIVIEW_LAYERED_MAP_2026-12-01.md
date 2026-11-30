# Многовидовая геометрия и независимые слои карты

Продолжение с `01ab87b`. Исторические сравнения не запускались повторно; новые
проверки используют сохранённые RGB Small House. Исходные данные и GT не удалялись.

## Переиспользуемый PyCOLMAP

`uirs.methods.multiview.reconstruct_pycolmap(images, ids, output, camera,
options)` извлечён из `lab_geometry_models.py`. Вход — RGB-пути, устойчивые
уникальные ID, известная общая матрица `K` и `ColmapOptions`. Выход — позы,
список реконструированных компонент, версии/параметры, а также исходная
PyCOLMAP database и модели в output. Через options можно менять число SIFT
признаков, размер кадра, потоки, seed, минимальный размер модели и лимит
времени. Скрипт остался совместимым CLI-адаптером и отдельно поддерживает
MapAnything/MASt3R; их реализации не переписаны.

PyCOLMAP использует SIFT, геометрическую проверку пар, инкрементальную SfM и
Bundle Adjustment с фиксированными intrinsics. Для `K` в пикселях модель
проекции имеет вид `u=fx X/Z+cx`, `v=fy Y/Z+cy`. Возвращаемый
`T_map_camera` инвертирует `cam_from_world`; он переводит координаты камеры
в локальную систему реконструированной компоненты. При RGB-only масштаб и
глобальная система координат неизвестны. Вход не содержит depth или GT.

Новый exploratory набор: три соседние исходные позиции × две высоты при одном
направлении (6 кадров). Повышен лишь бюджет признаков до4096. Запуск очереди
завершился технически успешно за4.19с, но **не построил ни одной модели**:
в журнале PyCOLMAP нет устойчивой начальной пары (0/6 зарегистрированных).
Это отрицательный результат для данной геометрии/текстуры/разрешения, а не
вывод о непригодности SfM или превосходстве иных моделей. Короткий запуск
не дал достоверного sampled RSS-пика; ноль в checkpoint не означает нулевую RAM.

```bash
python3 scripts/lab_queue.py configs/lab/house-colmap-two-height-check.json --execute
```

Полные database/log/estimates остались в `.lab/queue/house-colmap-two-height`;
[входные кадры](../configs/scenarios/house-two-height-geometry-rgb.json) и
[сводка с SHA/параметрами](lab_evidence/2026-12-01/multiview-map/run-summary.json)
сохранены. Для нового опыта нужен свежий набор с плотнее связанными видами,
а для метрической оценки — отдельное выравнивание результата с GT *после*
получения оценки.

## LayeredMap v2

`LayeredMap.load()` теперь принимает старый v1 и v2. В v2 места, физические
переходы, reference-наблюдения и каждый именованный визуальный граф лежат в
отдельном JSON. `layer_sha256` покрывает каждый payload и проверяется при
загрузке; изменение любого файла вызывает ошибку. Внешние исходные фото и
архивные исходные графы записаны в provenance, но не копируются в карту:
проверка их доступности остаётся обязанностью dataset/workflow. Загрузка карты
не читает пиксели и evaluation/query GT. `visual_graph(name)` выбирает граф
без изменения физического слоя; визуальные связи не становятся маршрутами.

Из прежних данных собрана v2 карта с 4 местами, 3 физически проверенными
переходами, 143 reference-наблюдениями и двумя визуальными графами
EigenPlaces/CosPlace (порог0.90). В этом маленьком графе их три ребра
**совпали**; здесь нет свидетельства различия методов. Снимок всех JSON
с сохранёнными хешами: [manifest](lab_evidence/2026-12-01/multiview-map/map/layered-map-v2.json).

![Физический и визуальный слои на плане](lab_evidence/2026-12-01/multiview-map/place-graphs.png)

Проверка replay с EigenPlaces-дескрипторами и явно выбранным CosPlace-графом
успешно обработала первые12 query. Это регрессия нового формата и выбора
слоя, не новая независимая оценка качества. Предсказания записаны до чтения
query GT. Воспроизведение карты требует нового output, чтобы не переписать
предыдущий manifest:

```bash
.lab/envs/cpu-geometry/bin/python scripts/lab_build_layered_map.py \
  --output .lab/datasets/house-sequences-v1/my-layered-map-v2.json \
  --visual-graph eigenplaces=.lab/results/house-sequence-eigenplaces-v1/all-visual0.90-graphs.json \
  --visual-graph cosplace=.lab/results/house-sequence-cosplace-v1/all-visual0.90-graphs.json
.lab/envs/cpu-geometry/bin/python scripts/lab_replay_layered_map.py \
  --map .lab/datasets/house-sequences-v1/my-layered-map-v2.json \
  --features .lab/features/house-sequences-v1/eigenplaces \
  --visual-graph cosplace --query-limit 12 \
  --output .lab/results/my-v2-replay-12
```

Для этого опыта графы мест используют авторские прямоугольные области;
они не являются окончательной семантической/геометрической картой дома.
Следующий полезный опыт — строить visual/geometry graph по более плотным
наблюдениям и расширить физически подтверждённое покрытие до развилок/циклов.
