# Где проверять результаты

[Реестр](EXPERIMENT_REGISTRY.csv) связывает вопросы, протоколы и числа. Номер означает серию с общим сравнением. Варианты внутри серии не считаются независимыми опытами. Здесь приведены дополнительные срезы и пути до файлов. Для Git указан последний коммит изменения файла в изученном диапазоне. Снимок всего опыта определяется полем git_sha. Дата обозначает фиксацию, часы съёмки неизвестны. Для чтения старой редакции подходит команда вида `git show fc7d828:docs/DUST2_TOPOLOGY.md`.

## Что проверено численно

**A** означает частичный пересчёт по сохранённым выходам. Он не подтверждает независимость съёмки, обучение, время и все побочные утверждения. **B** означает сохранённые результаты, обычно агрегаты. **L** относится к материалам только в локальном хранилище, полнота исходников не гарантирована. **C** отмечает отсутствие первичного подтверждения численного вывода.

* A01–A03. По [predictions.csv](../lab_evidence/dust2-anchor/predictions.csv) сгруппировать по split и посчитать точное равенство каждого столбца метке gt. В test из 640 для eigen, vote, v1, v2, x1, dense, wide, noisy, final получаются 311, 304, 609, 627, 603, 613, 622, 568, 625. У test_stress соответственно 273, 258, 623, 628, 593, 604, 610, 521, 623. Это повтор тех же поз с искажениями.
* R04. В [blocks.json](../lab_evidence/room/blocks.json) для stereo суммировать по 25 блокам вдоль нулевой оси. Первый столбец даёт 2126 известных. Четвёртый даёт 1539, 1652, 1712, 1718 совпадений M у global, frame, plain, full. Третий даёт 1596, 1719, 1771, 1776 попаданий по позиции. В двух последних строках 39 и 35 выдач вне маски.
* G01, G03. В [frames.jsonl](../lab_evidence/regression/frames.jsonl) взять все 450 строк и посчитать `pred[вариант][0] == "ok"`. Получено joint 349, balanced 385, first 345, both 396, pano 388, uniform 358, target 372, root 287, union 332. Наличие кандидата берётся отдельно из [office.json](../lab_evidence/regression/office.json).
* V01, V02. Сопоставлены по порядку h из fresh.jsonl.gz и gt, truth из profiles/base/audit.npz. Для непустых h проверено имя сцены, евклидово расстояние первых двух координат до gt, равенство place и truth и выдача места при truth < 0. Office и apartment_0 по 1800 кадров. В радиусе 0,5 м получено 1765 и 1795, дальше 2 м 2 и 0, отказов 28 и 5, совпадений M 1695 и 1713, вне маски 0 и 12. Согласуется с [defense.json](../lab_evidence/relay/defense.json). Проверка проезда по каждой клетке заново не исполнялась.
* D08. Отсутствует локальная выгрузка routes/grid.json. D09 — пример расчёта прироста площади в тексте алгоритма. ST02 — сохранён ручной рецепт для другого габарита, самостоятельная численная проверка всех четырёх состояний по нему не выполнена. Для этих трёх строк опора на текст явно обозначена.

## Сохранённые в Git материалы

Показаны все файлы области lab_evidence, затронутые веткой. Число у JSON означает размер верхнего уровня, у таблиц число строк данных, у NPZ число членов. Знак «+» указывает на хотя бы одно байтовое совпадение SHA-256 в отобранной части .lab. Прочерк не означает расхождение расчётов. «Доп.» означает вспомогательный материал серии, без прямой ссылки из строки CSV.


### dust2-anchor

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [comparison.png](../lab_evidence/dust2-anchor/comparison.png) | Доп. | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 78425 | — | — |
| [depth_check.csv](../lab_evidence/dust2-anchor/depth_check.csv) | Доп. | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 1600 | 31 | + |
| [frames.csv](../lab_evidence/dust2-anchor/frames.csv) | A04 | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 665750 | 3594 | — |
| [graph.json](../lab_evidence/dust2-anchor/graph.json) | Доп. | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 16906 | 4 | + |
| [map.json](../lab_evidence/dust2-anchor/map.json) | A01 | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 74823 | 10 | + |
| [predictions.csv](../lab_evidence/dust2-anchor/predictions.csv) | A01, A02, A03 | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 161406 | 1280 | — |
| [report.json](../lab_evidence/dust2-anchor/report.json) | A01, A02, A03, A04, A05, A06 | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 29979 | 17 | + |
| [test_confusion.csv](../lab_evidence/dust2-anchor/test_confusion.csv) | Доп. | [9b85043](https://github.com/Arturo-Fring/visual-localization/commit/9b85043c23615760bde19b0fdc6b65c416ac49b7) | 6416 | 55 | + |

### dust2-atlas

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [court-graph.json](../lab_evidence/dust2-atlas/court-graph.json) | AT06 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 17378 | 10 | — |
| [court-queries.csv](../lab_evidence/dust2-atlas/court-queries.csv) | AT04 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 149016 | 3910 | — |
| [court-windows.csv](../lab_evidence/dust2-atlas/court-windows.csv) | AT01 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 58642 | 598 | — |
| [court.json](../lab_evidence/dust2-atlas/court.json) | AT02, AT03, AT05 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 40839 | 52 | — |
| [matched.json](../lab_evidence/dust2-atlas/matched.json) | AT01, AT04 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 5552 | 2 | — |
| [mid-graph.json](../lab_evidence/dust2-atlas/mid-graph.json) | AT06 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 26414 | 10 | — |
| [mid-queries.csv](../lab_evidence/dust2-atlas/mid-queries.csv) | Доп. | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 197987 | 5202 | — |
| [mid-windows.csv](../lab_evidence/dust2-atlas/mid-windows.csv) | AT01 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 95197 | 972 | — |
| [mid.json](../lab_evidence/dust2-atlas/mid.json) | AT02, AT03, AT05 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 44919 | 53 | — |
| [vault-graph.json](../lab_evidence/dust2-atlas/vault-graph.json) | AT06 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 5560 | 10 | — |
| [vault-queries.csv](../lab_evidence/dust2-atlas/vault-queries.csv) | AT04 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 42851 | 1156 | — |
| [vault-windows.csv](../lab_evidence/dust2-atlas/vault-windows.csv) | AT01 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 26028 | 264 | — |
| [vault.json](../lab_evidence/dust2-atlas/vault.json) | AT02, AT03, AT05 | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 39128 | 52 | — |
| [versions.txt](../lab_evidence/dust2-atlas/versions.txt) | Доп. | [49813dc](https://github.com/Arturo-Fring/visual-localization/commit/49813dce61b17cece0693c87e2b6e04790b4fc0d) | 2854 | 31 | — |

### dust2-field

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [court/actions.csv](../lab_evidence/dust2-field/court/actions.csv) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 12156 | 192 | — |
| [court/audit.json](../lab_evidence/dust2-field/court/audit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 1995 | 12 | + |
| [court/benefit.json](../lab_evidence/dust2-field/court/benefit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54468 | 26 | + |
| [court/calibration1.json](../lab_evidence/dust2-field/court/calibration1.json) | F01 | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 53848 | 4 | + |
| [court/calibration2.json](../lab_evidence/dust2-field/court/calibration2.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54487 | 4 | + |
| [court/diagnostics.json](../lab_evidence/dust2-field/court/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22666 | 14 | + |
| [court/parents.json](../lab_evidence/dust2-field/court/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2701 | 5 | — |
| [court/recording.json](../lab_evidence/dust2-field/court/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 260 | 10 | + |
| [court/sequence.json](../lab_evidence/dust2-field/court/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 20000 | 2 | + |
| [court/sha256.json](../lab_evidence/dust2-field/court/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2047 | 23 | — |
| [mid/actions.csv](../lab_evidence/dust2-field/mid/actions.csv) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 19823 | 308 | — |
| [mid/audit.json](../lab_evidence/dust2-field/mid/audit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 1998 | 12 | + |
| [mid/benefit.json](../lab_evidence/dust2-field/mid/benefit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54621 | 26 | + |
| [mid/calibration1.json](../lab_evidence/dust2-field/mid/calibration1.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54437 | 4 | + |
| [mid/calibration2.json](../lab_evidence/dust2-field/mid/calibration2.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54603 | 4 | + |
| [mid/diagnostics.json](../lab_evidence/dust2-field/mid/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22675 | 14 | + |
| [mid/parents.json](../lab_evidence/dust2-field/mid/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 4498 | 5 | — |
| [mid/recording.json](../lab_evidence/dust2-field/mid/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 264 | 10 | + |
| [mid/sequence.json](../lab_evidence/dust2-field/mid/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 20099 | 2 | + |
| [mid/sha256.json](../lab_evidence/dust2-field/mid/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2047 | 23 | — |
| [paired.json](../lab_evidence/dust2-field/paired.json) | F01 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 5385 | 50 | + |
| [round2/court/actions.csv](../lab_evidence/dust2-field/round2/court/actions.csv) | F04 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 16432 | 240 | — |
| [round2/court/audit.json](../lab_evidence/dust2-field/round2/court/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2494 | 15 | + |
| [round2/court/benefit.json](../lab_evidence/dust2-field/round2/court/benefit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 67234 | 32 | + |
| [round2/court/calibration2.json](../lab_evidence/dust2-field/round2/court/calibration2.json) | F02 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 54035 | 4 | + |
| [round2/court/diagnostics.json](../lab_evidence/dust2-field/round2/court/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 24395 | 14 | + |
| [round2/court/parents.json](../lab_evidence/dust2-field/round2/court/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2701 | 5 | — |
| [round2/court/recording.json](../lab_evidence/dust2-field/round2/court/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 258 | 10 | + |
| [round2/court/sequence.json](../lab_evidence/dust2-field/round2/court/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22297 | 2 | + |
| [round2/court/sha256.json](../lab_evidence/dust2-field/round2/court/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2348 | 26 | — |
| [round2/paired.json](../lab_evidence/dust2-field/round2/paired.json) | F02, F03 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 6860 | 55 | + |
| [round2/vault/actions.csv](../lab_evidence/dust2-field/round2/vault/actions.csv) | F04 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 7452 | 110 | — |
| [round2/vault/audit.json](../lab_evidence/dust2-field/round2/vault/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2488 | 15 | + |
| [round2/vault/benefit.json](../lab_evidence/dust2-field/round2/vault/benefit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 67490 | 32 | + |
| [round2/vault/calibration2.json](../lab_evidence/dust2-field/round2/vault/calibration2.json) | F02 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 54084 | 4 | + |
| [round2/vault/diagnostics.json](../lab_evidence/dust2-field/round2/vault/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 24332 | 14 | + |
| [round2/vault/parents.json](../lab_evidence/dust2-field/round2/vault/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 1192 | 5 | — |
| [round2/vault/recording.json](../lab_evidence/dust2-field/round2/vault/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 261 | 10 | + |
| [round2/vault/sequence.json](../lab_evidence/dust2-field/round2/vault/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22082 | 2 | + |
| [round2/vault/sha256.json](../lab_evidence/dust2-field/round2/vault/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2348 | 26 | — |
| [round3/court/actions.csv](../lab_evidence/dust2-field/round3/court/actions.csv) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22885 | 336 | — |
| [round3/court/audit.json](../lab_evidence/dust2-field/round3/court/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 3195 | 18 | + |
| [round3/court/benefit.json](../lab_evidence/dust2-field/round3/court/benefit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 33566 | 16 | + |
| [round3/court/calibration3.json](../lab_evidence/dust2-field/round3/court/calibration3.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 55779 | 4 | + |
| [round3/court/diagnostics.json](../lab_evidence/dust2-field/round3/court/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 29968 | 14 | + |
| [round3/court/parents.json](../lab_evidence/dust2-field/round3/court/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2701 | 5 | — |
| [round3/court/recording.json](../lab_evidence/dust2-field/round3/court/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 260 | 10 | + |
| [round3/court/sequence.json](../lab_evidence/dust2-field/round3/court/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 26577 | 2 | + |
| [round3/court/sha256.json](../lab_evidence/dust2-field/round3/court/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2893 | 32 | — |
| [round3/paired.json](../lab_evidence/dust2-field/round3/paired.json) | F03, F04 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 7724 | 69 | + |
| [round3/vault/actions.csv](../lab_evidence/dust2-field/round3/vault/actions.csv) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 10399 | 154 | — |
| [round3/vault/audit.json](../lab_evidence/dust2-field/round3/vault/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 3192 | 18 | + |
| [round3/vault/benefit.json](../lab_evidence/dust2-field/round3/vault/benefit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 33734 | 16 | + |
| [round3/vault/calibration3.json](../lab_evidence/dust2-field/round3/vault/calibration3.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 55652 | 4 | + |
| [round3/vault/diagnostics.json](../lab_evidence/dust2-field/round3/vault/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 29963 | 14 | + |
| [round3/vault/parents.json](../lab_evidence/dust2-field/round3/vault/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 1192 | 5 | — |
| [round3/vault/recording.json](../lab_evidence/dust2-field/round3/vault/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 259 | 10 | + |
| [round3/vault/sequence.json](../lab_evidence/dust2-field/round3/vault/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 26622 | 2 | + |
| [round3/vault/sha256.json](../lab_evidence/dust2-field/round3/vault/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2893 | 32 | — |
| [round4/court/audit.json](../lab_evidence/dust2-field/round4/court/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 1691 | 17 | + |
| [round4/court/live.json](../lab_evidence/dust2-field/round4/court/live.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 75 | 4 | — |
| [round4/court/recording.json](../lab_evidence/dust2-field/round4/court/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 115 | 3 | + |
| [round4/court/sha256.json](../lab_evidence/dust2-field/round4/court/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 623 | 7 | — |
| [round4/court/stream.json](../lab_evidence/dust2-field/round4/court/stream.json) | F05 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 16620 | 2 | + |
| [round4/paired.json](../lab_evidence/dust2-field/round4/paired.json) | F05 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 988 | 10 | — |
| [round4/vault/audit.json](../lab_evidence/dust2-field/round4/vault/audit.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 1691 | 17 | + |
| [round4/vault/live.json](../lab_evidence/dust2-field/round4/vault/live.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 75 | 4 | — |
| [round4/vault/recording.json](../lab_evidence/dust2-field/round4/vault/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 512 | 3 | + |
| [round4/vault/sha256.json](../lab_evidence/dust2-field/round4/vault/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 623 | 7 | — |
| [round4/vault/stream.json](../lab_evidence/dust2-field/round4/vault/stream.json) | F05 | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 16639 | 2 | + |
| [vault/actions.csv](../lab_evidence/dust2-field/vault/actions.csv) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 5495 | 88 | — |
| [vault/audit.json](../lab_evidence/dust2-field/vault/audit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 1996 | 12 | + |
| [vault/benefit.json](../lab_evidence/dust2-field/vault/benefit.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 54768 | 26 | + |
| [vault/calibration1.json](../lab_evidence/dust2-field/vault/calibration1.json) | F01 | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 53084 | 4 | + |
| [vault/calibration2.json](../lab_evidence/dust2-field/vault/calibration2.json) | Доп. | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/commit/7c5fc5ac865cd31862ad561a57f47f0353dbf497) | 53441 | 4 | + |
| [vault/diagnostics.json](../lab_evidence/dust2-field/vault/diagnostics.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 22538 | 14 | + |
| [vault/parents.json](../lab_evidence/dust2-field/vault/parents.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 1192 | 5 | — |
| [vault/recording.json](../lab_evidence/dust2-field/vault/recording.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 258 | 10 | + |
| [vault/sequence.json](../lab_evidence/dust2-field/vault/sequence.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 20052 | 2 | + |
| [vault/sha256.json](../lab_evidence/dust2-field/vault/sha256.json) | Доп. | [9cf8720](https://github.com/Arturo-Fring/visual-localization/commit/9cf87206e2d38c7ee283815e8ab24a83aaeb0286) | 2047 | 23 | — |

### dust2-lattice

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [audit.json](../lab_evidence/dust2-lattice/audit.json) | Доп. | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 2203 | 14 | + |
| [cadence.json](../lab_evidence/dust2-lattice/cadence.json) | L03 | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 834 | 3 | + |
| [diagnosis.json](../lab_evidence/dust2-lattice/diagnosis.json) | Доп. | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 22662 | 3 | + |
| [online.npz](../lab_evidence/dust2-lattice/online.npz) | Доп. | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 267927 | 7 | — |
| [readback.json](../lab_evidence/dust2-lattice/readback.json) | Доп. | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 7067 | 2 | + |
| [repeat.json](../lab_evidence/dust2-lattice/repeat.json) | L02, L03 | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 301821 | 3 | + |
| [test.json](../lab_evidence/dust2-lattice/test.json) | L01 | [c75e1d1](https://github.com/Arturo-Fring/visual-localization/commit/c75e1d1c9ccf0dc0c83d0c0ad0daa8236605a60f) | 184788 | 3 | + |

### dust2-motion

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [cameras.csv](../lab_evidence/dust2-motion/cameras.csv) | Доп. | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 62091 | 392 | — |
| [queries.csv](../lab_evidence/dust2-motion/queries.csv) | M05 | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 37803 | 1109 | — |
| [rebuild.json](../lab_evidence/dust2-motion/rebuild.json) | M02, M06 | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 425 | 8 | — |
| [summary.json](../lab_evidence/dust2-motion/summary.json) | M01, M02, M03, M04, M05 | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 25181 | 4 | — |
| [topology.json](../lab_evidence/dust2-motion/topology.json) | M04 | [c3b81e8](https://github.com/Arturo-Fring/visual-localization/commit/c3b81e891d92a42f208ab0680077d0b3fe459139) | 27568 | 8 | — |

### dust2-topology

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [comparison.json](../lab_evidence/dust2-topology/comparison.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 7738 | 5 | + |
| [court/acquisition.csv](../lab_evidence/dust2-topology/court/acquisition.csv) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 4200 | 131 | — |
| [court/audit.json](../lab_evidence/dust2-topology/court/audit.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 1467 | 13 | + |
| [court/check.json](../lab_evidence/dust2-topology/court/check.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 9987 | 3 | + |
| [court/confirm.json](../lab_evidence/dust2-topology/court/confirm.json) | T03, T04 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 11351 | 3 | + |
| [court/graph.json](../lab_evidence/dust2-topology/court/graph.json) | T05 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 165302 | 5 | + |
| [court/manifest.json](../lab_evidence/dust2-topology/court/manifest.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 1197 | 8 | — |
| [court/offset_visual.json](../lab_evidence/dust2-topology/court/offset_visual.json) | T02 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 21220 | 2 | + |
| [court/paths_graph.csv](../lab_evidence/dust2-topology/court/paths_graph.csv) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 2334 | 200 | + |
| [court/readback.json](../lab_evidence/dust2-topology/court/readback.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 436 | 6 | + |
| [court/route.json](../lab_evidence/dust2-topology/court/route.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 5048 | 5 | + |
| [court/space.json](../lab_evidence/dust2-topology/court/space.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 38551 | 5 | + |
| [court/sweep.json](../lab_evidence/dust2-topology/court/sweep.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 2251 | 120 | + |
| [court/swept.json](../lab_evidence/dust2-topology/court/swept.json) | T01 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 2113 | 10 | + |
| [court/visual.json](../lab_evidence/dust2-topology/court/visual.json) | T02 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 26432 | 2 | + |
| [mid/acquisition.csv](../lab_evidence/dust2-topology/mid/acquisition.csv) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 6764 | 209 | — |
| [mid/audit.json](../lab_evidence/dust2-topology/mid/audit.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 1461 | 13 | + |
| [mid/check.json](../lab_evidence/dust2-topology/mid/check.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 9967 | 3 | + |
| [mid/confirm.json](../lab_evidence/dust2-topology/mid/confirm.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 11344 | 3 | + |
| [mid/graph.json](../lab_evidence/dust2-topology/mid/graph.json) | T04, T05 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 235305 | 5 | + |
| [mid/manifest.json](../lab_evidence/dust2-topology/mid/manifest.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 1195 | 8 | — |
| [mid/offset_visual.json](../lab_evidence/dust2-topology/mid/offset_visual.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 21179 | 2 | + |
| [mid/paths_graph.csv](../lab_evidence/dust2-topology/mid/paths_graph.csv) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 2407 | 200 | + |
| [mid/readback.json](../lab_evidence/dust2-topology/mid/readback.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 241 | 6 | + |
| [mid/route.json](../lab_evidence/dust2-topology/mid/route.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 10177 | 5 | + |
| [mid/space.json](../lab_evidence/dust2-topology/mid/space.json) | T05 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 60191 | 5 | + |
| [mid/sweep.json](../lab_evidence/dust2-topology/mid/sweep.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 3348 | 176 | + |
| [mid/swept.json](../lab_evidence/dust2-topology/mid/swept.json) | T01 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 1716 | 10 | + |
| [mid/visual.json](../lab_evidence/dust2-topology/mid/visual.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 26424 | 2 | + |
| [vault/acquisition.csv](../lab_evidence/dust2-topology/vault/acquisition.csv) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 1741 | 55 | — |
| [vault/audit.json](../lab_evidence/dust2-topology/vault/audit.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 1461 | 13 | + |
| [vault/check.json](../lab_evidence/dust2-topology/vault/check.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 9969 | 3 | + |
| [vault/confirm.json](../lab_evidence/dust2-topology/vault/confirm.json) | T03, T04 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 11360 | 3 | + |
| [vault/graph.json](../lab_evidence/dust2-topology/vault/graph.json) | T05 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 57687 | 5 | + |
| [vault/manifest.json](../lab_evidence/dust2-topology/vault/manifest.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 1195 | 8 | — |
| [vault/offset_visual.json](../lab_evidence/dust2-topology/vault/offset_visual.json) | T02 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 21173 | 2 | + |
| [vault/paths_graph.csv](../lab_evidence/dust2-topology/vault/paths_graph.csv) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 2181 | 200 | + |
| [vault/readback.json](../lab_evidence/dust2-topology/vault/readback.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 126 | 6 | + |
| [vault/route.json](../lab_evidence/dust2-topology/vault/route.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 2134 | 5 | + |
| [vault/space.json](../lab_evidence/dust2-topology/vault/space.json) | Доп. | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 20637 | 5 | + |
| [vault/sweep.json](../lab_evidence/dust2-topology/vault/sweep.json) | Доп. | [fc7d828](https://github.com/Arturo-Fring/visual-localization/commit/fc7d828e6305cdd04d7489756315b4d672d8de13) | 813 | 45 | + |
| [vault/swept.json](../lab_evidence/dust2-topology/vault/swept.json) | T01 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 1077 | 10 | + |
| [vault/visual.json](../lab_evidence/dust2-topology/vault/visual.json) | T02 | [2514f49](https://github.com/Arturo-Fring/visual-localization/commit/2514f499ba90469c7309258b5eeb4fe30c7f7d7c) | 26357 | 2 | + |

### joint

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [budget-1_room.json](../lab_evidence/joint/budget-1_room.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2585 | 6 | — |
| [budget-1_xyz.json](../lab_evidence/joint/budget-1_xyz.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 5006 | 6 | — |
| [budget-3_walking_xyz.json](../lab_evidence/joint/budget-3_walking_xyz.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2572 | 6 | — |
| [budget-apartment_0.json](../lab_evidence/joint/budget-apartment_0.json) | J06 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 6398 | 6 | — |
| [budget-chess.json](../lab_evidence/joint/budget-chess.json) | J06 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 5459 | 6 | — |
| [budget-dust.json](../lab_evidence/joint/budget-dust.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2563 | 6 | — |
| [budget-office.json](../lab_evidence/joint/budget-office.json) | J06 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 6331 | 6 | — |
| [budget-office2.json](../lab_evidence/joint/budget-office2.json) | J06, J08 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 5583 | 6 | — |
| [checks.json](../lab_evidence/joint/checks.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 1129 | 9 | — |
| [forced.json](../lab_evidence/joint/forced.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 692 | 4 | — |
| [map-1_room.json](../lab_evidence/joint/map-1_room.json) | J03 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2171 | 16 | — |
| [map-1_xyz.json](../lab_evidence/joint/map-1_xyz.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2146 | 16 | — |
| [map-3_walking_xyz.json](../lab_evidence/joint/map-3_walking_xyz.json) | J04 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 1827 | 16 | — |
| [map-apartment_0.json](../lab_evidence/joint/map-apartment_0.json) | J02 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2176 | 16 | — |
| [map-chess.json](../lab_evidence/joint/map-chess.json) | J02 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2182 | 16 | — |
| [map-dust.json](../lab_evidence/joint/map-dust.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 1791 | 16 | — |
| [map-office.json](../lab_evidence/joint/map-office.json) | J02 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2937 | 17 | — |
| [pairs-1_room.json](../lab_evidence/joint/pairs-1_room.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3540 | 4 | — |
| [pairs-1_xyz.json](../lab_evidence/joint/pairs-1_xyz.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3521 | 4 | — |
| [pairs-3_walking_xyz.json](../lab_evidence/joint/pairs-3_walking_xyz.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3183 | 4 | — |
| [pairs-apartment_0.json](../lab_evidence/joint/pairs-apartment_0.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3739 | 4 | — |
| [pairs-chess.json](../lab_evidence/joint/pairs-chess.json) | J01 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3527 | 4 | — |
| [pairs-dust.json](../lab_evidence/joint/pairs-dust.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 4794 | 4 | — |
| [pairs-office.json](../lab_evidence/joint/pairs-office.json) | J01 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 4839 | 4 | — |
| [rerun.json](../lab_evidence/joint/rerun.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 2164 | 10 | — |
| [runtime-1-base.json](../lab_evidence/joint/runtime-1-base.json) | J08 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 291 | 13 | — |
| [runtime-12-base.json](../lab_evidence/joint/runtime-12-base.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 291 | 13 | — |
| [runtime-12-fresh.json](../lab_evidence/joint/runtime-12-fresh.json) | J08 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 294 | 13 | — |
| [runtime-5-base.json](../lab_evidence/joint/runtime-5-base.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 292 | 13 | — |
| [runtime-5-fresh.json](../lab_evidence/joint/runtime-5-fresh.json) | Доп. | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 295 | 13 | — |
| [scores-1_room.json](../lab_evidence/joint/scores-1_room.json) | J05 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 4979 | 12 | — |
| [scores-1_xyz.json](../lab_evidence/joint/scores-1_xyz.json) | J05 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 4892 | 12 | — |
| [scores-3_walking_xyz.json](../lab_evidence/joint/scores-3_walking_xyz.json) | J04, J05 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3836 | 12 | — |
| [scores-apartment_0.json](../lab_evidence/joint/scores-apartment_0.json) | J05, J10 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 6788 | 14 | — |
| [scores-chess.json](../lab_evidence/joint/scores-chess.json) | J05, J07 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 4991 | 12 | — |
| [scores-dust.json](../lab_evidence/joint/scores-dust.json) | J09 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 3792 | 12 | — |
| [scores-office.json](../lab_evidence/joint/scores-office.json) | J05, J07, J10 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 6855 | 14 | — |
| [scores-office2.json](../lab_evidence/joint/scores-office2.json) | J05, J07, J10 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 6943 | 14 | — |
| [stress.json](../lab_evidence/joint/stress.json) | J03, J04, J09, G06 | [182fba5](https://github.com/Arturo-Fring/visual-localization/commit/182fba5850908deed2acc92787800cb69fee63df) | 5181 | 5 | — |

### regression

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [archives.json](../lab_evidence/regression/archives.json) | G08 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 100488 | 9 | — |
| [budget.json](../lab_evidence/regression/budget.json) | W03 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 1794 | 5 | — |
| [causal.json](../lab_evidence/regression/causal.json) | B01 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 7193 | 8 | — |
| [checks.json](../lab_evidence/regression/checks.json) | Доп. | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 82 | 3 | — |
| [confidence.json](../lab_evidence/regression/confidence.json) | B03 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 7897 | 8 | — |
| [confidence2.json](../lab_evidence/regression/confidence2.json) | B03 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 1521 | 4 | — |
| [corridor.json](../lab_evidence/regression/corridor.json) | B05 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 2902 | 15 | — |
| [corridor2.json](../lab_evidence/regression/corridor2.json) | B05 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 3109 | 15 | — |
| [factors.json](../lab_evidence/regression/factors.json) | B04 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 3483 | 2 | — |
| [fallback.json](../lab_evidence/regression/fallback.json) | B02 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 1129 | 6 | — |
| [field.sha256](../lab_evidence/regression/field.sha256) | Доп. | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 1611 | 16 | — |
| [followup.json](../lab_evidence/regression/followup.json) | G03 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 2711 | 5 | — |
| [frames.jsonl](../lab_evidence/regression/frames.jsonl) | G01, G02, G03 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 268631 | 450 | — |
| [history.json](../lab_evidence/regression/history.json) | G04 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 57079 | 8 | — |
| [intervene.json](../lab_evidence/regression/intervene.json) | B04 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 2646 | 2 | — |
| [levels.json](../lab_evidence/regression/levels.json) | P04, W01 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 534 | 13 | — |
| [noise.json](../lab_evidence/regression/noise.json) | B03 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 758 | 5 | — |
| [office.json](../lab_evidence/regression/office.json) | G01, G03, G07 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 24582 | 13 | — |
| [physical.json](../lab_evidence/regression/physical.json) | G05 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 12721 | 9 | — |
| [real_relay.json](../lab_evidence/regression/real_relay.json) | Z01, Z02, Z03 | [a03cdea](https://github.com/Arturo-Fring/visual-localization/commit/a03cdea1372a3ab87b5b1103d31c1beea03420ec) | 1033 | 6 | — |
| [renew.json](../lab_evidence/regression/renew.json) | B02 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 1140 | 6 | — |
| [resurvey.json](../lab_evidence/regression/resurvey.json) | P02 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 918 | 7 | — |
| [rrd.json](../lab_evidence/regression/rrd.json) | Доп. | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 477 | 2 | — |
| [sequence.json](../lab_evidence/regression/sequence.json) | P01, P02, P03, P04 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 34598 | 10 | — |
| [stream.json](../lab_evidence/regression/stream.json) | P01, P03 | [2acf6f6](https://github.com/Arturo-Fring/visual-localization/commit/2acf6f6a362337c5f9023fdf606f7c3ddb4745c1) | 2920 | 5 | — |
| [trace.json](../lab_evidence/regression/trace.json) | G02 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 27158 | 3 | — |
| [transfer.json](../lab_evidence/regression/transfer.json) | G04 | [56bbc55](https://github.com/Arturo-Fring/visual-localization/commit/56bbc550cb95f5a576474ef8e25f6a7d3f40658c) | 7596 | 4 | — |
| [wheel_relay.json](../lab_evidence/regression/wheel_relay.json) | W05, W06, W07, W08, W09 | [1ebe12c](https://github.com/Arturo-Fring/visual-localization/commit/1ebe12c3cdfa6b1c8be9146625a29b98f188afc8) | 13706 | 4 | — |
| [wheel_relay.sha256](../lab_evidence/regression/wheel_relay.sha256) | Доп. | [1ebe12c](https://github.com/Arturo-Fring/visual-localization/commit/1ebe12c3cdfa6b1c8be9146625a29b98f188afc8) | 1560 | 15 | — |
| [wheel_survey.json](../lab_evidence/regression/wheel_survey.json) | W01, W02, W04 | [1211594](https://github.com/Arturo-Fring/visual-localization/commit/121159466331d22b16655558dc63907197936f66) | 9870 | 14 | — |

### relay

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [acquisition.json](../lab_evidence/relay/acquisition.json) | Y05 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 2896 | 3 | — |
| [audit.json](../lab_evidence/relay/audit.json) | Доп. | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 15574 | 5 | — |
| [blind.json](../lab_evidence/relay/blind.json) | Y03 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 21550 | 3 | — |
| [controls.json](../lab_evidence/relay/controls.json) | Y02 | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 5158 | 6 | — |
| [defense.json](../lab_evidence/relay/defense.json) | V01, V02 | [ef3a934](https://github.com/Arturo-Fring/visual-localization/commit/ef3a93471647808b1aad6eba0dc400a85a8d6117) | 1951 | 2 | — |
| [defense.sha256](../lab_evidence/relay/defense.sha256) | Доп. | [ef3a934](https://github.com/Arturo-Fring/visual-localization/commit/ef3a93471647808b1aad6eba0dc400a85a8d6117) | 2462 | 24 | — |
| [descent.json](../lab_evidence/relay/descent.json) | Y09 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 880 | 8 | — |
| [development.json](../lab_evidence/relay/development.json) | Y08, V01, V02 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 10050 | 10 | — |
| [east.json](../lab_evidence/relay/east.json) | Y05 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 2828 | 5 | — |
| [field.json](../lab_evidence/relay/field.json) | Y08 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 576 | 4 | — |
| [frozen.sha256](../lab_evidence/relay/frozen.sha256) | Доп. | [78800a7](https://github.com/Arturo-Fring/visual-localization/commit/78800a728eeae29193f1b8ff9303c8f70073f77b) | 821 | 9 | — |
| [graph_effect.json](../lab_evidence/relay/graph_effect.json) | Y06, Y07 | [62bc8a9](https://github.com/Arturo-Fring/visual-localization/commit/62bc8a94130dce7637d4e5b03787a27290c4b553) | 6933 | 5 | — |
| [guarded.json](../lab_evidence/relay/guarded.json) | Y05 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 182 | 2 | — |
| [independence.json](../lab_evidence/relay/independence.json) | Y03 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 192 | 6 | — |
| [links.json](../lab_evidence/relay/links.json) | Y01 | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 2997 | 2 | — |
| [matched.json](../lab_evidence/relay/matched.json) | Y04 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 8890 | 6 | — |
| [models.json](../lab_evidence/relay/models.json) | Доп. | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 921 | 13 | — |
| [outage.json](../lab_evidence/relay/outage.json) | Y05 | [afffe00](https://github.com/Arturo-Fring/visual-localization/commit/afffe0056dd983cf10692d067b216915ff26a46a) | 2840 | 5 | — |
| [separation.json](../lab_evidence/relay/separation.json) | Доп. | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 371 | 5 | — |
| [summary.json](../lab_evidence/relay/summary.json) | Y02 | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 34711 | 4 | — |
| [veto.json](../lab_evidence/relay/veto.json) | Y04 | [05236e9](https://github.com/Arturo-Fring/visual-localization/commit/05236e966ede7efb73376589d902b6283952f662) | 3078 | 2 | — |

### room

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [blocks.json](../lab_evidence/room/blocks.json) | R01, R04, R05 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 42952 | 5 | — |
| [local.json](../lab_evidence/room/local.json) | R05 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 94018 | 6 | — |
| [online.json](../lab_evidence/room/online.json) | R08 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 97 | 4 | — |
| [paired.json](../lab_evidence/room/paired.json) | R04 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 397 | 4 | — |
| [surfaces.json](../lab_evidence/room/surfaces.json) | R06, R07 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 12092 | 6 | — |
| [survey.json](../lab_evidence/room/survey.json) | R01, R02, R03 | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 76478 | 24 | — |
| [weights.npz](../lab_evidence/room/weights.npz) | Доп. | [5aeef90](https://github.com/Arturo-Fring/visual-localization/commit/5aeef90f8ab2eb3e263362c1875cee0c8a0b33d3) | 3440 | 9 | — |

### studio

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [summary.json](../lab_evidence/studio/summary.json) | ST01 | [7fd3fa8](https://github.com/Arturo-Fring/visual-localization/commit/7fd3fa8cca47a8703fba692d1f4ffd21ab639b1e) | 7758 | 6 | — |

### survey_lab

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [audit.json](../lab_evidence/survey_lab/audit.json) | S06, S13 | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 33946 | 10 | — |
| [changes.json](../lab_evidence/survey_lab/changes.json) | S05 | [d411510](https://github.com/Arturo-Fring/visual-localization/commit/d41151092f3017844e0eea40fb79d655ea255cea) | 609 | 3 | — |
| [checks.json](../lab_evidence/survey_lab/checks.json) | Доп. | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 1317 | 9 | — |
| [conflicts.json](../lab_evidence/survey_lab/conflicts.json) | S03 | [1f0d940](https://github.com/Arturo-Fring/visual-localization/commit/1f0d94021c75a3b32ff47ad9280f2f92123cdde2) | 1784 | 5 | — |
| [fallback.json](../lab_evidence/survey_lab/fallback.json) | S04 | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 1514 | 2 | — |
| [independent.json](../lab_evidence/survey_lab/independent.json) | S07 | [957ae5e](https://github.com/Arturo-Fring/visual-localization/commit/957ae5ea576202f9972a1b84e7765999f24d3318) | 1040 | 4 | — |
| [legacy-relay.json](../lab_evidence/survey_lab/legacy-relay.json) | S06 | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/commit/02ba8a2decf42c56f913d965a0400c54b5caf114) | 8799 | 3 | — |
| [mapping.json](../lab_evidence/survey_lab/mapping.json) | S01, S11 | [de7ea38](https://github.com/Arturo-Fring/visual-localization/commit/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123) | 6431 | 21 | — |
| [metrics.json](../lab_evidence/survey_lab/metrics.json) | S01, S02, S05, S11, S12, S13, S14 | [de7ea38](https://github.com/Arturo-Fring/visual-localization/commit/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123) | 141099 | 90 | — |
| [places.json](../lab_evidence/survey_lab/places.json) | S02 | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 1032 | 9 | — |
| [replay.json](../lab_evidence/survey_lab/replay.json) | S08 | [d411510](https://github.com/Arturo-Fring/visual-localization/commit/d41151092f3017844e0eea40fb79d655ea255cea) | 7214 | 8 | — |
| [room-transfer.json](../lab_evidence/survey_lab/room-transfer.json) | S06 | [37a7329](https://github.com/Arturo-Fring/visual-localization/commit/37a732905e7f78e6f809eef060920b750d361c1a) | 2082 | 2 | + |
| [route.json](../lab_evidence/survey_lab/route.json) | S09 | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/commit/02ba8a2decf42c56f913d965a0400c54b5caf114) | 649 | 10 | — |
| [runtime.json](../lab_evidence/survey_lab/runtime.json) | S08 | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 3309 | 12 | — |
| [sources.sha256](../lab_evidence/survey_lab/sources.sha256) | Доп. | [1c92b61](https://github.com/Arturo-Fring/visual-localization/commit/1c92b6155c233dcd6231b957f0d766a77d483c58) | 865 | 9 | + |
| [spectral.json](../lab_evidence/survey_lab/spectral.json) | S03, S10 | [de7ea38](https://github.com/Arturo-Fring/visual-localization/commit/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123) | 2155 | 5 | — |
| [synthesis.json](../lab_evidence/survey_lab/synthesis.json) | S04 | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/commit/02ba8a2decf42c56f913d965a0400c54b5caf114) | 5406 | 3 | — |

### transfer

| Файл | Серия | Версия | Байт | Записей | Копия |
|---|---|---|---|---|---|
| [combined.json](../lab_evidence/transfer/combined.json) | X02, X03, X04, X05, X06, X07 | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 65748 | 7 | — |
| [graph.npz](../lab_evidence/transfer/graph.npz) | Доп. | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 2316311 | 6 | — |
| [limit.npy](../lab_evidence/transfer/limit.npy) | Доп. | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 132 | — | — |
| [metric-dev.json](../lab_evidence/transfer/metric-dev.json) | Доп. | [0230442](https://github.com/Arturo-Fring/visual-localization/commit/02304429c90f3501df9665be9a1ff80cb13056f0) | 81327 | 4 | + |
| [metric-stress.json](../lab_evidence/transfer/metric-stress.json) | Доп. | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 254274 | 4 | + |
| [metric-test.json](../lab_evidence/transfer/metric-test.json) | X02 | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 254129 | 4 | + |
| [motion-dev.json](../lab_evidence/transfer/motion-dev.json) | X01 | [979e698](https://github.com/Arturo-Fring/visual-localization/commit/979e698ef7e52cdecb8dd25e7b5d9c7a34357fec) | 76677 | 4 | + |
| [motion-test.json](../lab_evidence/transfer/motion-test.json) | X01 | [979e698](https://github.com/Arturo-Fring/visual-localization/commit/979e698ef7e52cdecb8dd25e7b5d9c7a34357fec) | 80123 | 4 | + |
| [poses.json](../lab_evidence/transfer/poses.json) | X01, X02 | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 6874 | 2 | — |
| [temporal.npz](../lab_evidence/transfer/temporal.npz) | Доп. | [c7d5558](https://github.com/Arturo-Fring/visual-localization/commit/c7d55587a4e0eaf9be2531ad74fc1b79d50eae16) | 2419008 | 6 | — |

## Заменённые версии результатов

Внутри строки слева направо идут сохранённые редакции, включая действующую.

| Путь | Снимки |
|---|---|
| docs/lab_evidence/dust2-field/court/sequence.json | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/blob/7c5fc5ac865cd31862ad561a57f47f0353dbf497/docs/lab_evidence/dust2-field/court/sequence.json) → [9cf8720](https://github.com/Arturo-Fring/visual-localization/blob/9cf87206e2d38c7ee283815e8ab24a83aaeb0286/docs/lab_evidence/dust2-field/court/sequence.json) |
| docs/lab_evidence/dust2-field/mid/sequence.json | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/blob/7c5fc5ac865cd31862ad561a57f47f0353dbf497/docs/lab_evidence/dust2-field/mid/sequence.json) → [9cf8720](https://github.com/Arturo-Fring/visual-localization/blob/9cf87206e2d38c7ee283815e8ab24a83aaeb0286/docs/lab_evidence/dust2-field/mid/sequence.json) |
| docs/lab_evidence/dust2-field/vault/sequence.json | [7c5fc5a](https://github.com/Arturo-Fring/visual-localization/blob/7c5fc5ac865cd31862ad561a57f47f0353dbf497/docs/lab_evidence/dust2-field/vault/sequence.json) → [9cf8720](https://github.com/Arturo-Fring/visual-localization/blob/9cf87206e2d38c7ee283815e8ab24a83aaeb0286/docs/lab_evidence/dust2-field/vault/sequence.json) |
| docs/lab_evidence/dust2-topology/court/check.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/check.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/check.json) |
| docs/lab_evidence/dust2-topology/court/confirm.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/confirm.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/confirm.json) |
| docs/lab_evidence/dust2-topology/court/graph.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/graph.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/graph.json) |
| docs/lab_evidence/dust2-topology/court/manifest.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/manifest.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/manifest.json) |
| docs/lab_evidence/dust2-topology/court/offset_visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/offset_visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/offset_visual.json) |
| docs/lab_evidence/dust2-topology/court/swept.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/swept.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/swept.json) |
| docs/lab_evidence/dust2-topology/court/visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/court/visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/court/visual.json) |
| docs/lab_evidence/dust2-topology/mid/check.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/check.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/check.json) |
| docs/lab_evidence/dust2-topology/mid/graph.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/graph.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/graph.json) |
| docs/lab_evidence/dust2-topology/mid/manifest.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/manifest.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/manifest.json) |
| docs/lab_evidence/dust2-topology/mid/offset_visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/offset_visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/offset_visual.json) |
| docs/lab_evidence/dust2-topology/mid/paths_graph.csv | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/paths_graph.csv) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/paths_graph.csv) |
| docs/lab_evidence/dust2-topology/mid/route.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/route.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/route.json) |
| docs/lab_evidence/dust2-topology/mid/space.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/space.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/space.json) |
| docs/lab_evidence/dust2-topology/mid/swept.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/swept.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/swept.json) |
| docs/lab_evidence/dust2-topology/mid/visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/mid/visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/mid/visual.json) |
| docs/lab_evidence/dust2-topology/vault/check.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/check.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/check.json) |
| docs/lab_evidence/dust2-topology/vault/confirm.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/confirm.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/confirm.json) |
| docs/lab_evidence/dust2-topology/vault/graph.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/graph.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/graph.json) |
| docs/lab_evidence/dust2-topology/vault/manifest.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/manifest.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/manifest.json) |
| docs/lab_evidence/dust2-topology/vault/offset_visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/offset_visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/offset_visual.json) |
| docs/lab_evidence/dust2-topology/vault/space.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/space.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/space.json) |
| docs/lab_evidence/dust2-topology/vault/swept.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/swept.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/swept.json) |
| docs/lab_evidence/dust2-topology/vault/visual.json | [fc7d828](https://github.com/Arturo-Fring/visual-localization/blob/fc7d828e6305cdd04d7489756315b4d672d8de13/docs/lab_evidence/dust2-topology/vault/visual.json) → [2514f49](https://github.com/Arturo-Fring/visual-localization/blob/2514f499ba90469c7309258b5eeb4fe30c7f7d7c/docs/lab_evidence/dust2-topology/vault/visual.json) |
| docs/lab_evidence/survey_lab/audit.json | [1f0d940](https://github.com/Arturo-Fring/visual-localization/blob/1f0d94021c75a3b32ff47ad9280f2f92123cdde2/docs/lab_evidence/survey_lab/audit.json) → [1c92b61](https://github.com/Arturo-Fring/visual-localization/blob/1c92b6155c233dcd6231b957f0d766a77d483c58/docs/lab_evidence/survey_lab/audit.json) |
| docs/lab_evidence/survey_lab/mapping.json | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/blob/02ba8a2decf42c56f913d965a0400c54b5caf114/docs/lab_evidence/survey_lab/mapping.json) → [d411510](https://github.com/Arturo-Fring/visual-localization/blob/d41151092f3017844e0eea40fb79d655ea255cea/docs/lab_evidence/survey_lab/mapping.json) → [1c92b61](https://github.com/Arturo-Fring/visual-localization/blob/1c92b6155c233dcd6231b957f0d766a77d483c58/docs/lab_evidence/survey_lab/mapping.json) → [de7ea38](https://github.com/Arturo-Fring/visual-localization/blob/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123/docs/lab_evidence/survey_lab/mapping.json) |
| docs/lab_evidence/survey_lab/metrics.json | [02ba8a2](https://github.com/Arturo-Fring/visual-localization/blob/02ba8a2decf42c56f913d965a0400c54b5caf114/docs/lab_evidence/survey_lab/metrics.json) → [d411510](https://github.com/Arturo-Fring/visual-localization/blob/d41151092f3017844e0eea40fb79d655ea255cea/docs/lab_evidence/survey_lab/metrics.json) → [1c92b61](https://github.com/Arturo-Fring/visual-localization/blob/1c92b6155c233dcd6231b957f0d766a77d483c58/docs/lab_evidence/survey_lab/metrics.json) → [de7ea38](https://github.com/Arturo-Fring/visual-localization/blob/de7ea3837717fa37b82f9b1aa5d3b2b1b014b123/docs/lab_evidence/survey_lab/metrics.json) |

## Локальные ссылки реестра

Пути относительно корня репозитория. Хеш относится к доступной при аудите копии. Внешнему читателю они недоступны из одного клона.

| ID | Файл | SHA-256 |
|---|---|---|
| D05, D07 | .lab/dust2/global-audit-connected.json | f1a7673b0b54c66102be588520dc2cc32527411d70d57b3ca15d92c35b569e19 |
| D05 | .lab/dust2/global-audit-expanded.json | c0e46e44a71fe44ca755b2601e5a70e70d89bca796db935d1ebfdc3cfd4e188f |
| D07 | .lab/dust2/global-connectors.log | aa7d953cdb67f475aee162f173e30776f6ad2fefd65c5ee6954be37c80d15824 |
| D06 | .lab/dust2/global-survey-analysis/summary.json | ce681bcb00ce8888e61f0c2f818a619802e2f85a9dc32ddb4fc7bed3dd727f91 |
| D06 | .lab/dust2/global-survey/simulation/survey.json | 9e4b9b22fb257b215fe6d6caaf986d1c3572f8418ef83fd6b6e9ea00fb5a4130 |
| D02 | .lab/dust2/original-extended/sensor/query.json | a2a8e1e8bef419c30e4c062a978108d6ec2ad895e10e7d186b4b6daf252d6410 |
| D02 | .lab/dust2/original-extended/sensor/reference.json | f66f1d89056e3f5b8f0674dd9866d97dc2adb23bcc446da825270056ec993526 |
| D02 | .lab/dust2/original-extended/status.json | 62a2ec7ea23aed9b55d5588aa911617482704992eeb912b0d6c9a87ea7f781a1 |
| D01 | .lab/dust2/original-pilot/simulation/routes.json | ddaab257c03c4fd55fa80dbb11049f2966b48e1c370dc34291a3d248eeafc82b |
| D01 | .lab/dust2/original-pilot/status.json | 62a2ec7ea23aed9b55d5588aa911617482704992eeb912b0d6c9a87ea7f781a1 |
| D04 | .lab/dust2/place-study/study.json | cf2709bdc47170e898be066a75bcc438c7c2b67f6e6e55715c198608a544cc24 |
| D11 | .lab/dust2/study/dust-only-report.json | 3cca33ac06751ac8b888e6f391b4116aa9e2bc0ea23da897ad942af53cde7603 |
| D11 | .lab/dust2/study/local-repeat.log | d5db45d9b1ca3c7a9abfd4a2a7341c8e210f8a0381b5bdcf34ac07917176def6 |
| D11 | .lab/dust2/study/local-report.json | baf647facd3f3994a2ec69e0640a3f3ffe501aa27282d90fc9c793b8fa9cb9ff |
| D11 | .lab/dust2/study/patches.json | 26c6ba05e09597ac70310c5f3ddac32d846f723cb3ca6d204c877334727ef785 |
| D10 | .lab/dust2/study/wheel-linked.json | 5cf51416df64ee627229d9a64cd099f6f2777331e9294b919723907e2b46f119 |
| D10 | .lab/dust2/study/wheel-report.json | 80308054c78ebc0a269d0602282acb99a27d4f70f0446a963368623ef7c7effb |
| D03 | .lab/dust2/topology-demo/angles.json | 1618fbdef145b007dce955b0576977682755de190f911700c25cd3d7fa1fca85 |
| D03 | .lab/dust2/topology-demo/design.json | 7a9c1e505e48507e014b1908b4efd40af398cf8cbfc4a46fae2992bcfcd40559 |
| V01 | .lab/studio/office/fresh.jsonl.gz | d6dd9374a46c6a8d31979616a24761ad0f1c218993fc502a815515c40001df1a |
| V01 | .lab/studio/office/profiles/base/audit.npz | 0ed3c1870d4ee9b9e8c975476e9010c04d860d2f2c883dbdc6c39eb57022b79b |
| V02 | .lab/studio/replica/fresh.jsonl.gz | dc1703f853c33a2bb6c2fc19615494361fcb743dee63c71a237696a832873090 |
| V02 | .lab/studio/replica/profiles/base/audit.npz | 88627dd041098874316a1aa9330cf3011f42c46053be1d4204e0079738d5281e |
| S14 | .lab/survey_lab/1_room-submaps-guided.json | 1853963adbfb859011cb1286f1bdb3d202992dbc368a7118a5aee850c0bc9ef3 |
| S14 | .lab/survey_lab/apartment_0-full-guided.json | cc979abb27323735a8578d6ce5af3bbb1f95736ef9e2e9182770e14371edc22d |
| S14 | .lab/survey_lab/chess-submaps-guided.json | 3512c24b9ae682bbd6fff472c90ca4ccfb7f816ac8fae71bfc5adba93407e947 |
| S14 | .lab/survey_lab/office-submaps-guided.json | 2b79c47e07585832a21e708849895f64ed7c9bd9e9c341676a89ffb3092b86de |

## Survey Lab по конфигурациям S01–S14

Для каждой записи [metrics.json](../lab_evidence/survey_lab/metrics.json) приведено поле stream. Все числа кроме размеров и числа опор относятся к ответам. Мир у разрозненных частей нельзя интерпретировать как единую позу без проверки совмещения. Прочерк означает отсутствие оценки. У вариантов отличаются банк и множество адресов.

| Ключ | Опор | Известно / всего | Принято внутри | Локально | S | Грубых | Вне, false |
|---|---|---|---|---|---|---|---|
| 1_desk/full/base | 23 | 72/72 | 72 | 72 | 54 | 0 | 0 |
| 1_desk/full/fast | 23 | 72/72 | 72 | 72 | 54 | 0 | 0 |
| 1_desk/full/hybrid | 15 | 72/72 | 71 | 71 | 57 | 0 | 0 |
| 1_desk/full/sift | 23 | 72/72 | 65 | 65 | 49 | 0 | 0 |
| 1_desk/full/sparse | 8 | 72/72 | 71 | 71 | 57 | 0 | 0 |
| 1_desk/full/stress | 23 | 72/72 | 69 | 69 | 57 | 0 | 0 |
| 1_desk2/submaps/base | 32 | 75/75 | 72 | 72 | 62 | 0 | 0 |
| 1_desk2/submaps/fast | 32 | 75/75 | 72 | 72 | 63 | 0 | 0 |
| 1_desk2/submaps/stress | 32 | 75/75 | 68 | 68 | 61 | 0 | 0 |
| 1_room/submaps/always | 57 | 159/159 | 116 | 116 | 86 | 0 | 0 |
| 1_room/submaps/base | 57 | 159/159 | 116 | 116 | 86 | 0 | 0 |
| 1_room/submaps/fast | 57 | 159/159 | 116 | 116 | 84 | 0 | 0 |
| 1_room/submaps/flow | 57 | 159/159 | 119 | 119 | 89 | 0 | 0 |
| 1_room/submaps/four | 57 | 159/159 | 116 | 116 | 86 | 0 | 0 |
| 1_room/submaps/online | 57 | 159/159 | 119 | 119 | 89 | 0 | 0 |
| 1_room/submaps/stable | 57 | 159/159 | 117 | 117 | 88 | 0 | 0 |
| 1_room/submaps/stress | 57 | 159/159 | 112 | 112 | 83 | 0 | 0 |
| 3_sitting_xyz/masked/semantic | 84 | 148/148 | 147 | 147 | 41 | 0 | 0 |
| 3_sitting_xyz/submaps/base | 7 | 148/148 | 148 | 148 | 127 | 0 | 0 |
| 3_sitting_xyz/submaps/flow | 7 | 148/148 | 148 | 148 | 125 | 0 | 0 |
| 3_sitting_xyz/submaps/semantic | 7 | 148/148 | 142 | 142 | 129 | 0 | 0 |
| 3_sitting_xyz/submaps/stable | 7 | 148/148 | 148 | 148 | 130 | 0 | 0 |
| 3_sitting_xyz/submaps/stress | 7 | 148/148 | 148 | 148 | 116 | 0 | 0 |
| 3_walking_xyz/masked/semantic | 21 | 101/101 | 101 | 101 | 74 | 0 | 0 |
| 3_walking_xyz/submaps/base | 16 | 101/101 | 101 | 101 | 62 | 0 | 0 |
| 3_walking_xyz/submaps/fast | 16 | 101/101 | 101 | 101 | 63 | 0 | 0 |
| 3_walking_xyz/submaps/flow | 16 | 101/101 | 101 | 101 | 54 | 0 | 0 |
| 3_walking_xyz/submaps/semantic | 16 | 101/101 | 101 | 101 | 60 | 0 | 0 |
| 3_walking_xyz/submaps/stable | 16 | 101/101 | 101 | 101 | 64 | 0 | 0 |
| 3_walking_xyz/submaps/stress | 16 | 101/101 | 99 | 99 | 61 | 0 | 0 |
| apartment_0/ffs/base | 147 | 300/300 | 210 | 207 | 105 | 1 | 0 |
| apartment_0/fixed/base | 32 | 300/300 | 89 | 89 | 78 | 0 | 0 |
| apartment_0/full/always | 124 | 300/300 | 218 | 216 | 158 | 0 | 0 |
| apartment_0/full/base | 124 | 300/300 | 218 | 216 | 158 | 0 | 0 |
| apartment_0/full/black | 124 | 300/300 | 178 | 177 | 133 | 0 | 0 |
| apartment_0/full/budget | 83 | 300/300 | 212 | 209 | 154 | 0 | 0 |
| apartment_0/full/compact | 124 | 300/300 | 180 | 178 | 127 | 0 | 0 |
| apartment_0/full/fast | 124 | 300/300 | 219 | 217 | 162 | 0 | 0 |
| apartment_0/full/flow | 124 | 300/300 | 218 | 217 | 158 | 0 | 0 |
| apartment_0/full/foreign | 124 | 0/150 | 0 | 0 | 0 | 0 | 0 |
| apartment_0/full/four | 124 | 300/300 | 209 | 207 | 158 | 0 | 0 |
| apartment_0/full/hybrid | 83 | 300/300 | 200 | 197 | 147 | 0 | 0 |
| apartment_0/full/jump | 124 | 300/300 | 218 | 217 | 158 | 0 | 0 |
| apartment_0/full/live | 124 | 300/300 | 218 | 216 | 158 | 0 | 0 |
| apartment_0/full/online | 124 | 300/300 | 219 | 218 | 158 | 0 | 0 |
| apartment_0/full/outage | 124 | 300/300 | 178 | 177 | 130 | 0 | 0 |
| apartment_0/full/sift | 124 | 300/300 | 156 | 153 | 132 | 0 | 0 |
| apartment_0/full/sparse | 42 | 300/300 | 203 | 200 | 149 | 0 | 0 |
| apartment_0/full/stable | 124 | 300/300 | 208 | 206 | 151 | 0 | 0 |
| apartment_0/full/stress | 124 | 300/300 | 173 | 173 | 127 | 0 | 0 |
| apartment_0/full/virtual | 41 | 300/300 | 140 | 132 | 91 | 0 | 0 |
| apartment_0/mono/base | 225 | 300/300 | 208 | 175 | 36 | 0 | 0 |
| apartment_0/no_turn/base | 99 | 300/300 | 216 | 213 | 146 | 0 | 0 |
| apartment_0/partial/base | 60 | 217/300 | 115 | 114 | 110 | 0 | 1 |
| apartment_0/schedule/base | 121 | 300/300 | 216 | 215 | 160 | 0 | 0 |
| apartment_0/sgbm/base | 125 | 300/300 | 212 | 210 | 124 | 0 | 0 |
| apartment_0/thin/base | 107 | 300/300 | 212 | 210 | 124 | 0 | 0 |
| apartment_0/thin/extra | 207 | 300/300 | 214 | 213 | 126 | 0 | 0 |
| apartment_0/variable/base | 108 | 300/300 | 214 | 212 | 150 | 0 | 0 |
| chess/submaps/always | 30 | 200/200 | 164 | 164 | 124 | 0 | 0 |
| chess/submaps/base | 30 | 200/200 | 164 | 164 | 124 | 0 | 0 |
| chess/submaps/black | 30 | 200/200 | 137 | 137 | 99 | 0 | 0 |
| chess/submaps/budget | 19 | 200/200 | 167 | 167 | 121 | 0 | 0 |
| chess/submaps/compact | 30 | 200/200 | 153 | 153 | 111 | 0 | 0 |
| chess/submaps/fast | 30 | 200/200 | 166 | 166 | 126 | 0 | 0 |
| chess/submaps/flow | 30 | 200/200 | 165 | 165 | 120 | 0 | 0 |
| chess/submaps/four | 30 | 200/200 | 163 | 163 | 122 | 0 | 0 |
| chess/submaps/hybrid | 19 | 200/200 | 154 | 154 | 125 | 0 | 0 |
| chess/submaps/jump | 30 | 200/200 | 175 | 175 | 132 | 0 | 0 |
| chess/submaps/live | 30 | 200/200 | 164 | 164 | 124 | 0 | 0 |
| chess/submaps/online | 30 | 200/200 | 169 | 169 | 125 | 0 | 0 |
| chess/submaps/sift | 30 | 200/200 | 132 | 132 | 103 | 0 | 0 |
| chess/submaps/sparse | 10 | 200/200 | 152 | 152 | 123 | 0 | 0 |
| chess/submaps/stable | 30 | 200/200 | 164 | 164 | 130 | 0 | 0 |
| chess/submaps/stress | 30 | 200/200 | 156 | 156 | 113 | 0 | 0 |
| chess/submaps/virtual | 9 | 200/200 | 102 | 101 | 75 | 0 | 0 |
| chess/thin/base | 30 | 200/200 | 170 | 170 | 122 | 0 | 0 |
| chess/thin/extra | 59 | 200/200 | 165 | 165 | 120 | 0 | 0 |
| office/full/base | 62 | 209/300 | 15 | 12 | 8 | 2 | 0 |
| office/submaps/always | 852 | 209/300 | 108 | 103 | 47 | 2 | 3 |
| office/submaps/base | 852 | 209/300 | 108 | 103 | 47 | 2 | 3 |
| office/submaps/chair | 852 | 435/450 | 337 | 324 | 236 | 2 | 0 |
| office/submaps/compact | 852 | 209/300 | 91 | 90 | 44 | 0 | 3 |
| office/submaps/door | 852 | 435/450 | 282 | 266 | 205 | 3 | 0 |
| office/submaps/fast | 852 | 209/300 | 110 | 105 | 49 | 2 | 3 |
| office/submaps/flow | 852 | 209/300 | 109 | 103 | 47 | 1 | 3 |
| office/submaps/four | 852 | 209/300 | 99 | 93 | 45 | 1 | 3 |
| office/submaps/new | 852 | 435/450 | 366 | 358 | 258 | 3 | 0 |
| office/submaps/online | 852 | 209/300 | 112 | 105 | 48 | 2 | 3 |
| office/submaps/stable | 852 | 209/300 | 105 | 100 | 47 | 0 | 3 |

## Навигатор по таблицам первичных отчётов

Ссылки на строки закреплены на конечном SHA. До раздела предыдущих протоколов включена только актуальная таблица EXPERIMENT_PROTOCOL. Здесь есть и несводимые к одной цифре варианты, включая цену, интервалы, режим отказа и выбор профиля.

| Документ | Первая строка | Строк данных | Заголовок |
|---|---|---|---|
| DUST2_ANCHOR | [50](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ANCHOR.md#L50-L60) | 9 | Метод · RGB · С искажениями · >2 м RGB · >2 м с искажениями |
| DUST2_ATLAS | [21](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L21-L25) | 3 | Зона · Назначение · Вершины сети / места · Путь, м · RGB / ключевые · Окна · Запросы |
| DUST2_ATLAS | [77](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L77-L85) | 7 | Метод · Изображение · Медиана RMSE окна, см · p95, см · Поворот за шаг, ° · AbsRel Z, % · с/окно |
| DUST2_ATLAS | [122](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L122-L134) | 11 | Метод · Mid ATE, м · Court · Vault |
| DUST2_ATLAS | [196](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L196-L209) | 12 | Банк и правило · Mid, 153 · Court, 115 · Vault, 34 |
| DUST2_ATLAS | [251](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L251-L256) | 4 | Сеть · Mid · Court · Vault |
| DUST2_ATLAS | [268](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L268-L274) | 5 | Оценка · Mid · Court · Vault |
| DUST2_ATLAS | [291](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ATLAS.md#L291-L295) | 3 | Зона · Места · Переходы по опорным камерам · С участием мостов · Связи по ≥25 трекам · Правильно в собственной разметке |
| DUST2_FIELD | [30](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_FIELD.md#L30-L37) | 6 | Серия и зона · Константа Mid · Покрытие · Взвешенные треки S · Деревья v2 |
| DUST2_FIELD | [61](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_FIELD.md#L61-L70) | 8 | План · Серия 1 · Серия 2 · Серия 3 |
| DUST2_FIELD | [95](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_FIELD.md#L95-L105) | 9 | Карта и правило · Верный адрес внутри · XY ≤25 см · XY >2 м · Адрес снаружи · Медиана задержки |
| DUST2_GLOBAL_SURVEY | [44](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_GLOBAL_SURVEY.md#L44-L50) | 5 | Причина отказа · Число |
| DUST2_GLOBAL_SURVEY | [125](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_GLOBAL_SURVEY.md#L125-L129) | 3 | Размер вокселя, м · Z ≤ 5 м · Z ≤ 10 м · Z ≤ 15 м |
| DUST2_GLOBAL_SURVEY | [137](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_GLOBAL_SURVEY.md#L137-L140) | 2 | Пары · Число · Медиана расстояния · Медиана EigenPlaces · Медиана Jaccard · Положительный Jaccard |
| DUST2_GLOBAL_SURVEY | [145](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_GLOBAL_SURVEY.md#L145-L150) | 4 | Наблюдение · Пара · Расстояние · Cosine · Jaccard |
| DUST2_GLOBAL_SURVEY | [160](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_GLOBAL_SURVEY.md#L160-L166) | 5 | Операция · Время · Пиковый RSS |
| DUST2_LATTICE | [21](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_LATTICE.md#L21-L28) | 6 | Запись и кадры · Что проверить |
| DUST2_LATTICE | [73](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_LATTICE.md#L73-L87) | 13 | Метод · Адрес · Точный · Грубые · Вне · Подмена карты · Пропуск |
| DUST2_LATTICE | [95](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_LATTICE.md#L95-L107) | 11 | Метод · Адрес · Точный · Грубые · Вне · Подмена карты · Пропуск |
| DUST2_LATTICE | [113](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_LATTICE.md#L113-L118) | 4 | risk_soft минус контроль · Точные · Грубые · Вне |
| DUST2_LATTICE | [138](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_LATTICE.md#L138-L142) | 3 | Занятость · Осталось / внутри · risk_soft точные / грубые · risk_single точные / грубые |
| DUST2_MOTION | [102](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_MOTION.md#L102-L114) | 11 | Карта и локализатор · Верно fresh / 95 · Ответов / 95 · Верно test / 378 |
| DUST2_MOTION | [143](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_MOTION.md#L143-L148) | 4 | Масштаб для поз SfM · Множитель · Совмещение · ATE, м · Верно fresh / 95 |
| DUST2_MOTION | [176](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_MOTION.md#L176-L181) | 4 | Источник · Полнота свободных из 26 066 · Конфликты / проверенные свободные · Поверхности в пределах двух ячеек от эталона |
| DUST2_MOTION | [217](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_MOTION.md#L217-L223) | 5 | Проход · Кадров · Ответов · Собственная область · Метка Anchor |
| DUST2_ORIGINAL_EXTENDED | [68](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ORIGINAL_EXTENDED.md#L68-L73) | 4 | Режим · Reference, дБ · Query, дБ · Время двух кадров с подготовкой |
| DUST2_ORIGINAL_EXTENDED | [87](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ORIGINAL_EXTENDED.md#L87-L90) | 2 | Проезд · Длина · RGB-D пары · Проверенные объёмы шасси |
| DUST2_ORIGINAL_PILOT | [85](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ORIGINAL_PILOT.md#L85-L89) | 3 | Пара слоёв · Обе поверхности найдены · Расхождение ≤ 10 см · Медиана / p95 модуля |
| DUST2_ORIGINAL_PILOT | [105](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ORIGINAL_PILOT.md#L105-L108) | 2 | Проезд · Длина · Макс. скорость · Макс. уклон опорной плоскости · Макс. остаток опоры |
| DUST2_PLACE_STUDY | [29](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_PLACE_STUDY.md#L29-L34) | 4 | Стратегия · Позиции · Направления |
| DUST2_PLACE_STUDY | [120](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_PLACE_STUDY.md#L120-L129) | 8 | Узел · Стратегия · Азимут · Покрытие · Избыточность · Jaccard соседей |
| DUST2_ROUTES | [110](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ROUTES.md#L110-L113) | 2 | Геометрический профиль · Центры · Подтверждённые отрезки · Компоненты детальной решётки |
| DUST2_ROUTES | [122](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ROUTES.md#L122-L129) | 6 | Автоматический проезд · Длина, м · Повторные отсчёты центров · Независимые циклы в пройденных линиях |
| DUST2_ROUTES | [150](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_ROUTES.md#L150-L158) | 7 | Пара · Наблюдение у края компоненты |
| DUST2_TOPOLOGY | [49](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_TOPOLOGY.md#L49-L53) | 3 | Серия на каждую зону · Способ получения · Что проверяет |
| DUST2_TOPOLOGY | [67](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_TOPOLOGY.md#L67-L72) | 4 | Метод · Mid · Court · Vault |
| DUST2_TOPOLOGY | [78](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_TOPOLOGY.md#L78-L82) | 3 | Зона · Крупные области · Места · Мест с компонентой хода · Компоненты / рёбра · Разрывы евклидовых мест · Допустимые прямые внутри места |
| DUST2_TOPOLOGY | [92](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_TOPOLOGY.md#L92-L99) | 6 | Проверка · Mid · Court · Vault |
| DUST2_TOPOLOGY | [113](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/DUST2_TOPOLOGY.md#L113-L122) | 8 | Court + Vault, точное место · passes / 2 400 · offset / 1 200 · reserve / 1 800 |
| EXPERIMENT_PROTOCOL | [9](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/EXPERIMENT_PROTOCOL.md#L9-L25) | 15 | Показатель · Office · Replica apartment_0 |
| FIELD_TRANSFER | [11](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L11-L18) | 6 | Запись · Есть / всего · Relay Fresh · Максимум инлайеров |
| FIELD_TRANSFER | [32](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L32-L37) | 4 | Метод · Случайные, 968 · Два уровня, 256 · Движение, 3 356 · Адрес в движении |
| FIELD_TRANSFER | [47](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L47-L57) | 9 | Кандидаты, движение · Есть из 335 · Верно по числу инлайеров |
| FIELD_TRANSFER | [75](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L75-L81) | 5 | Набор на кадре · Возможный максимум · Без переноса массы · С фильтром |
| FIELD_TRANSFER | [94](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L94-L100) | 5 | Запись · Старые пары · Только новые · Резерв · Приобретено / потеряно резервом |
| FIELD_TRANSFER | [108](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L108-L111) | 2 | Проезд · RGB · До 2 м и 45° · Такая опора в восьмёрке · Верный PnP среди всех · PnP · Фотомодель и история |
| FIELD_TRANSFER | [121](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L121-L127) | 5 | Правильные лидеры · Только 1,5 px · + опорные пиксели и Z · + общий сдвиг · Масштаб Office · Добавочная ковариация Office |
| FIELD_TRANSFER | [137](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L137-L143) | 5 | Измерения · Office, 852 камеры · apartment_0, 124 камеры |
| FIELD_TRANSFER | [153](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L153-L158) | 4 | Сборка · Связи · Ошибка связи >25 см · Компоненты · Крупнейшая · Центры в 0,5 м |
| FIELD_TRANSFER | [166](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/FIELD_TRANSFER.md#L166-L170) | 3 | Входы · Есть · PnP · Фотомодель · С историей · Точный адрес с историей |
| REGRESSION | [17](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L17-L24) | 6 | Вопрос · Что фиксировано · Что менялось |
| REGRESSION | [36](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L36-L46) | 9 | Банк · Виды · Ракурс · Нашёл · Есть поза · Верно · Грубые · Отказ · >90° / 218 · ≤45° / 160 |
| REGRESSION | [62](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L62-L68) | 5 | Вариант · Office 300 · M238 · Office 2 450 · M444 · Studio 450 · M446 · Новый 450 · M446 |
| REGRESSION | [78](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L78-L84) | 5 | Первая диагностическая причина потери · Кадры · Как проверить |
| REGRESSION | [92](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L92-L100) | 7 | На 450 RGB · Есть PnP · Есть верная · Итог · Грубые · Отказ |
| REGRESSION | [108](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L108-L115) | 6 | Задача графа · Изолированный контроль · Вывод |
| REGRESSION | [123](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L123-L132) | 8 | Одна выдача, новая серия · Медиана / p90 центра опор, см · ≤0,1 м и 5° · ≤0,5 м и 20° |
| REGRESSION | [170](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L170-L177) | 6 | Статус · Что устанавливают данные · Действие |
| REGRESSION | [210](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L210-L219) | 8 | Решение · Верных поз · Грубых · Отказов · M верно · M ошибочно |
| REGRESSION | [259](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION.md#L259-L264) | 4 | Медиана центра в см · PGO · BA архива · Точная производная · Без Z в треках |
| REGRESSION_PHYSICS | [9](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION_PHYSICS.md#L9-L15) | 5 | Источник · Сторона, м · Низ / верх, м · Угол и уклон · Неровность, м · Дискретизация |
| REGRESSION_PHYSICS | [30](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/REGRESSION_PHYSICS.md#L30-L40) | 9 | Поверхность · Пар · ROOM · Только сторона 0,45 · Joint · Joint с 27° · Wheel · м² ROOM → Joint |
| RELAY | [50](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/RELAY.md#L50-L61) | 10 | Метод на blind · XYZ ≤0,5 м · Адрес · >2 м · Отказ · Полезность |
| RELAY | [75](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/RELAY.md#L75-L82) | 6 | Выбор места · Верных адресов |
| RELAY | [96](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/RELAY.md#L96-L103) | 6 | Доступный банк · Политика · Верные позы в покрытой части · Отказы в ней · Выдачи дальше 10 м · Из них грубые ошибки |
| RELAY | [117](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/RELAY.md#L117-L121) | 3 | Сцена · Верные XY до → после · Точные места · Грубые ошибки · Отказы |
| ROOM | [22](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/ROOM.md#L22-L30) | 7 | Вкладка · Что проверить |
| ROOM | [59](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/ROOM.md#L59-L65) | 5 | Сборка · Медиана XY Office / Replica, м · Масштаб Office / Replica · Верное место Office / Replica · Грубые |
| ROOM | [81](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/ROOM.md#L81-L88) | 6 | Стереокарта · До 50 см · Точное место · Грубые внутри · Выдачи вне маски · Отказы всего |
| ROOM | [104](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/ROOM.md#L104-L111) | 6 | Сцена · Точки · Меш · Гауссианы · PSNR меш / текстура / гауссианы, дБ |
| ROOM | [123](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/ROOM.md#L123-L130) | 6 | Карта · Запрошено · Построено · Прошло контроль · При меньшем квадрате 0,25 м, прошло из построенных |
| STUDIO | [20](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/STUDIO.md#L20-L30) | 9 | Вкладка · Как прочитать |
| STUDIO | [73](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/STUDIO.md#L73-L82) | 8 | Граф · Вершины, рёбра и веса · Роль |
| STUDIO | [92](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/STUDIO.md#L92-L99) | 6 | Сборка · Точно · Отказы из 1800 · Грубые · Вне · P90 XY, м · мс |
| STUDIO | [107](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/STUDIO.md#L107-L111) | 3 | Сборка · Площадь, м² · Компоненты · Области · Места · Рёбра · Путь, м |
| STUDIO | [178](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/STUDIO.md#L178-L183) | 4 | Снятые клетки · Версия · Компоненты · Путь |
| SURVEY_JOINT | [25](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L25-L30) | 4 | Office · Принято · ≤5 см и 3° · За 0,5 м или 20° · Точных на 36 разрывах · Точных при шуме · мс/пара |
| SURVEY_JOINT | [58](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L58-L66) | 7 | Карта · Компоненты до → после · Камер в крупнейшей после · Старый метод · Дерево · Общий вес · Ковариация · + BA |
| SURVEY_JOINT | [78](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L78-L86) | 7 | Банк · [Replica](../lab_evidence/joint/budget-apartment_0.json) · опор / верных · [Office](../lab_evidence/joint/budget-office.json) · опор / верных · [Office 2](../lab_evidence/joint/budget-office2.json) · верных / грубых · [Chess](../lab_evidence/joint/budget-chess.json) · опор / верных |
| SURVEY_JOINT | [94](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L94-L102) | 7 | Серия · Известно / всего · PnP верно / принято · Грубых в зоне · Верно в мире · S опоры · S ближайшей принятой · S по графу · S по дереву |
| SURVEY_JOINT | [116](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L116-L125) | 8 | Метод · Replica верных · Office верных / грубых · Office 2 верных / грубых · Chess верных |
| SURVEY_JOINT | [135](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L135-L139) | 3 | Проезд · M на опоре · M опоры · M ближайшей · M графа · M дерева · M проекции позы · Ошибок проекции внутри / выдано вне |
| SURVEY_JOINT | [149](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L149-L157) | 7 | Точки / словарь / K · Попаданий · Верных · Грубых · MB · мс |
| SURVEY_JOINT | [165](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_JOINT.md#L165-L171) | 5 | CPU, Chess 05 с TUM · Глобальных поисков / 290 · Новых пар · Среднее / p90 мс · Пик RSS MiB |
| SURVEY_LAB | [15](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L15-L21) | 5 | Этап · Вход · Выход |
| SURVEY_LAB | [49](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L49-L54) | 4 | Политика на Replica · Опор · Последний индекс из 326 · Верных локальных поз / 300 |
| SURVEY_LAB | [73](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L73-L82) | 8 | Серия · Известно · Опора · Ближайшая · Соседи · Общая · Соседи с согласием и историей |
| SURVEY_LAB | [86](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L86-L92) | 5 | Серия · Позы с одним PnP-лидером → согласие → история · Ответов в известной зоне · Грубых · Верных в общей системе |
| SURVEY_LAB | [108](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L108-L114) | 5 | Правило · Компонент · Адресов S · Верных поз · Грубых |
| SURVEY_LAB | [124](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L124-L128) | 3 | Сцена · Пар · Покрытие локальной проекцией · PSNR, дБ · Доля по Z · Совпадений один вид / общая карта / локальные связи / сдвиг одной опоры на 12 см |
| SURVEY_LAB | [134](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L134-L140) | 5 | Банк на одной и той же исходной реконструкции · Replica, видов / поз из 300 · Chess, видов / поз из 200 |
| SURVEY_LAB | [154](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L154-L159) | 4 | Глубина · Выбрано · Компонент · Верных локальных поз · Грубых |
| SURVEY_LAB | [195](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L195-L200) | 4 | Решение · Ответы в Chess · Верные позы · Точный адрес · Ложные в TUM |
| SURVEY_LAB | [212](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L212-L220) | 7 | Назначение M · Верно · Другое M · Нет места среди 235 · Присвоено M вне сетки среди 65 |
| SURVEY_LAB | [234](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L234-L239) | 4 | Серия · Среднее, мс · 8 / 4 / online · Верные позы · 8 / 4 / online · Глобальные поиски online · p95 online, мс · Пакет, МБ · RSS online, МиБ |
| SURVEY_LAB | [251](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/SURVEY_LAB.md#L251-L259) | 7 | Работа · Что взять для нашей задачи · Как сравнивать корректно |
| TRANSFER | [61](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/TRANSFER.md#L61-L64) | 2 | Обследование · Доступная область центров · Один круг · RGB-D за два прохода · Опоры после обработки |
| TRANSFER | [87](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/TRANSFER.md#L87-L96) | 8 | Метод · test · stress · frontier |
| TRANSFER | [120](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/docs/TRANSFER.md#L120-L123) | 2 | Сцена · Без запаса · 45 см · С запасом · Всего пар |
| WHEEL | [90](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/scripts/dust2_study/WHEEL.md#L90-L97) | 6 | Пара · Кратчайший путь, м |
| WHEEL | [128](https://github.com/Arturo-Fring/visual-localization/blob/ef3a93471647808b1aad6eba0dc400a85a8d6117/scripts/dust2_study/WHEEL.md#L128-L134) | 5 | Исходные группы · Первый отказ на исходной хорде · Длина вставки, м · Разница высот концов, м · Решение |
