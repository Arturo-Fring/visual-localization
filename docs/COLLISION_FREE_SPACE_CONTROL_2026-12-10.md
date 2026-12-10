# RGB-D свободное пространство и независимый контроль collision-мешами

## Почему потребовался второй режим

Пилотная RGB-D сетка помечала XY-клетку свободной при одном свободном
вокселе между `z=0,2` и `1,4 м`. Луч на высоте камеры может пройти над
низким препятствием; unknown не означает свободно. Кроме того, радиус
круглой базы `0,3 м` ещё не описывает всю форму youBot, высоту корпуса,
опору на полу и динамику. Поэтому граф из RGB-D остаётся **кандидатным**.

Чувствительность на прежних пяти картах (0,25 м/воксель, 16 кадров
Bookstore и по 4 на остальные миры):

| Мир | `z≥0,2`, ≥1 уровень | `z≥0,05`, ≥1 | `z≥0,2`, ≥3 | `z≥0,05`, ≥3 |
|---|---:|---:|---:|---:|
| Bookstore | 860 | 478 | 396 | 120 |
| Hospital | 840 | 217 | 714 | 167 |
| Clearpath Office | 981 | 332 | 705 | 207 |
| 3DGEMS Office Small | 589 | 179 | 536 | 141 |
| Small Warehouse | 1103 | 392 | 698 | 207 |

Числа — допустимые центры той же базы, а не процент покрытия сцены.
Снижение нижней границы захватывает нижний воксель (центр 0,125 м),
но при 0,25 м может спутать пол и низкий предмет. Требование трёх
разных свободных уровней уменьшает влияние одного случайного луча,
но не является доказательством вертикального зазора. Эти варианты
намеренно не объявлены «исправленной» картой; нужен более тонкий
воксель и независимая геометрия пола.

![Чувствительность Bookstore](lab_evidence/2026-12-10/scenes/free-space-sensitivity/bookstore-sensitivity.png)

## Контроль исходной геометрией Gazebo

Для Bookstore `gz sdf -p` в существующем ROS Noetic/Gazebo 11 контейнере
развернул 139 экземпляров collision. 138 ссылаются на существующие DAE;
у Spotlight_01 в SDF указано `aws_Spotlight_01_collision.DAE`, тогда как
реальный файл имеет начальное `aws_spotlight_01...` в нижнем регистре.
Этот экземпляр **не заменён** visual-мешем и учтён как отсутствующий.

25 уникальных доступных DAE экспортированы штатным Assimp в отдельный
игнорируемый кэш PLY. Экспорт учитывает заявленные единицы COLLADA и
возвращает оси из Assimp Y_UP в Gazebo Z_UP. Развёрнутый SDF содержит
нулевые локальные позы звеньев и collision; код отклоняет ненулевые,
чтобы не потерять преобразование. Для каждого экземпляра применяется
`T_world_model` из SDF и масштаб mesh. Open3D вокселизирует **поверхность**
в вертикальной полосе 0,05–1,4 м. Отдельная плоскость пола ниже полосы
исключается. По XY-проекции поверхности расширяем препятствие диском
радиуса 0,3 м и сравниваем с прежними RGB-D кандидатами.

В пределах прямоугольника RGB-D Bookstore найдена **1291 collision-клетка**.
Из 860 прежних кандидатных центров **285 (33,1%)** попадают в расширенную
collision-маску. Это измеренный конфликт двух представлений, а не
подтверждённая частота столкновений: вокселизация поверхности имеет
дискретизационную ошибку, один ресурс отсутствует, объём мешей не заполнен,
а движение youBot в Gazebo не выполнялось. Тем не менее такое расхождение
запрещает использовать прежние 860 центров как гарантированно безопасные.

![Bookstore: независимый collision-контроль](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/collision-control/collision-comparison.png)

Синий — кандидат RGB-D, красный — collision-поверхность, жёлтый — конфликт
кандидата с расширенной collision-маской. Необследованное поле серое.
Числа, маски и неполный URI сохранены в
[`collision-comparison.json`](lab_evidence/2026-12-10/scenes/aws-bookstore-reference/collision-control/collision-comparison.json)
и `collision-comparison.npz`. Кэш DAE/PLY и большой развёрнутый SDF в Git
не включены; исходные модели остаются в `.lab/sources/worlds/aws-bookstore`.

## Воспроизведение

```bash
cd /home/arthur-u/uirs/research-lab
bash scripts/lab_prepare_bookstore_collision.sh
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  .lab/envs/cpu-geometry/bin/python scripts/lab_compare_collision_bookstore.py \
  .lab/cache/bookstore-expanded.sdf .lab/sources/worlds/aws-bookstore \
  .lab/cache/collision-ply \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/free-space/free_space2d.npz \
  docs/lab_evidence/2026-12-10/scenes/aws-bookstore-reference/collision-control
PYTHONPATH=. MPLCONFIGDIR=.lab/cache/matplotlib \
  .lab/envs/cpu-geometry/bin/python scripts/lab_free_space_sensitivity.py \
  docs/lab_evidence/2026-12-10/scenes/free-space-sensitivity \
  docs/lab_evidence/2026-12-10/scenes/*/free-space/occupancy3d.npz
```

Простой импортируемый пример:
[`examples/library/check_collision_geometry.py`](../examples/library/check_collision_geometry.py).
Отдельный результат не позволяет объявить переходы физически проверенными.
Следующий этап — точная проверка `collision` всего корпуса и пола в Gazebo
на коротких маршрутах, после дополнительной съёмки допустимых позиций.
