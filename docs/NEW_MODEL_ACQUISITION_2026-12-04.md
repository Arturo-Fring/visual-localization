# Новые модели: фактическая загрузка и первая проверка

Перед загрузкой: 791 ГБ свободного места на системном разделе,
9,1 ГиБ доступной RAM, 4,0 ГиБ свободного swap. Новые веса не входят
в Git. Каталоги `.lab/downloads/` содержат файлы источников, а
`.lab/weights/<sha256>` — жёсткие ссылки на те же inode, без второй копии.
Скрипт `scripts/lab_register_download.py` проверяет SHA256 и обновляет
локальный `.lab/weights/registry.json`.
Для больших моделей есть воспроизводимая очередь
`configs/lab/new-model-downloads.json` и
`scripts/lab_download_new_models.py`: один файл/модель за раз,
проверка свободного пространства с системным резервом 30 ГБ, затем
сверка с опубликованным SHA256 и регистрация. `--status` показывает
частично скачанные байты. Повторный запуск возобновляет HF-загрузку.
Очередь Pi3X→VGGT запущена как пользовательский
`uirs-new-model-downloads-retry.service` через `systemd-run`: ограничение RAM
сервиса 3 ГиБ (включает файловый кэш), CPU 100%, время 4 часа.
Pi3X и VGGT скачаны и зарегистрированы. После временного сбоя DNS
загрузка VGGT была возобновлена и завершена; скрипт повторяет сетевые
запросы с паузой. Состояние и журнал:

```bash
systemctl --user status uirs-new-model-downloads-retry.service
journalctl --user -u uirs-new-model-downloads-retry.service -f
python3 scripts/lab_download_new_models.py --status
```

После окончания сервис автоматически сверит SHA256 обоих весов с HF и
создаст центральные жёсткие ссылки. Если сервис завершится с ошибкой,
`python3 scripts/lab_download_new_models.py` возобновит оставшиеся файлы.

| Кандидат | Источник | Объём | Текущий статус |
|---|---|---:|---|
| Depth Anything 3 Small | `depth-anything/DA3-SMALL` | 137 МБ | SHA256 совпал с HF; CPU inference проверен на двух кадрах; масштаб неметрический |
| UniDepth V2 ViT-S/14 | `lpiccinelli/unidepth-v2-vits14` | 137 МБ | SHA256 совпал с HF; CPU inference проверен на кадре Small House |
| Metric3D V2 Small ONNX FP16 | `onnx-community/metric3d-vit-small` | 76 МБ | SHA256 совпал с HF; CPU forward проверен |
| Pi3 | `yyfz233/Pi3` | 3,8 ГБ | Скачан, SHA256 совпал с опубликованным HF |
| Pi3X | `yyfz233/Pi3X` | 5,4 ГБ | Скачан, SHA256 совпал с HF, зарегистрирован |
| VGGT-1B | `facebook/VGGT-1B` | 5,0 ГБ | Скачан, локальный SHA256 совпал с HF; центральная жёсткая ссылка проверена; inference впереди |
| MUSIQ SPAQ | Google Research `gresearch/musiq/spaq_ckpt.npz` | 163 МБ | Скачан, зарегистрирован SHA256 |
| BoQ ResNet50 | Авторский релиз `amaralibey/Bag-of-Queries/v1.0` | 96 МБ | Скачан; CPU-дескрипторы проверены на 8 видах |
| SelaVPR | Официальный Google Drive из README | 1,85 ГБ | Скачан, SHA256 записан, ZIP-целостность проверена; inference впереди |

HF-ревизии первой тройки: DA3 Small
`e08cab65ca0ec38e7826075418411ab90cab4da3`, UniDepth V2 Small
`038c238f06c87b6c2f5b3749fd51fbf442b1f218`, Metric3D ONNX
`ee63b95d92d2f629b3e019e88f57eea7c1e97d4b`. Их SHA256 совпали
с опубликованными файловыми указателями HF. Архив MUSIQ содержит 498
массивов, safetensors DA3 — 437 тензоров, UniDepth — 352; ZIP-проверки
MUSIQ, BoQ и SelaVPR прошли. Это проверка целостности и структуры,
не корректности предсказаний.

Лицензии, указанные в карточках **конкретных HF-весов**: DA3 Small —
Apache-2.0, Metric3D ONNX — CC0-1.0, Pi3 — BSD-2-Clause, Pi3X и
VGGT-1B — CC-BY-NC-4.0. У UniDepth V2 Small поле лицензии в карточке
отсутствует; условия этого веса оставлены неподтверждёнными.

Первая **функциональная** проверка новой модели выполнена для Metric3D
ONNX на одном сохранённом RGB 224×224 в отдельном CPU-процессе с пределом
адресного пространства 3 ГиБ. Получены `predicted_depth` 1×224×224,
`predicted_normal` 1×3×224×224 и `normal_confidence` 1×224×224.
Время загрузки 0,46 с, forward 0,35 с, пик RSS 316 224 КиБ.
Сохранён `lab_evidence/2026-12-04/metric3d-onnx-probe.json`.
Диагностические PNG сырых выходов: `metric3d-depth.png`,
`metric3d-normals.png`, `metric3d-confidence.png` в том же каталоге.
**Это не оценка качества:** официальный preprocessing и пересчёт
канонической глубины в метры ещё не сверены.

BoQ ResNet50 16384 проверен на тех же восьми RGB с преобразованием
из авторского README (384×384, ImageNet-нормализация). Одна модель
переиспользуется между кадрами, веса загружаются локально через
`torch.load(weights_only=True)` без повторного сетевого запроса.
Дескрипторы имеют размер 8×16384 и единичную L2-норму; время на кадр
до 0,52 с, пик RSS **573 292 КиБ**. Сохранены сырые дескрипторы в
`.lab/results/boq-resnet50-cpu-2026-12-04/` и компактные
`lab_evidence/2026-12-04/boq-cpu.json`, `boq-similarity.png`.
Эти кадры не являются независимым query-набором, поэтому точность VPR
не заявляется. Запуск:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 prlimit --as=3221225472 --cpu=90 -- \
  .lab/envs/local-matching/bin/python examples/library/boq_cpu_descriptors.py
```

Для повторения проверки:

```bash
prlimit --as=3221225472 --cpu=90 -- .lab/envs/moge2-onnx/bin/python examples/library/metric3d_onnx_cpu_probe.py
```

Публичные источники: [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL),
[UniDepth V2 Small](https://huggingface.co/lpiccinelli/unidepth-v2-vits14),
[Metric3D ONNX](https://huggingface.co/onnx-community/metric3d-vit-small),
[Pi3/Pi3X](https://github.com/yyfz/Pi3),
[VGGT](https://github.com/facebookresearch/vggt),
[MUSIQ](https://github.com/google-research/google-research/blob/master/musiq/README.md),
[BoQ](https://github.com/amaralibey/Bag-of-Queries/releases/tag/v1.0),
[SelaVPR](https://github.com/Lu-Feng/SelaVPR).

![Сырая глубина Metric3D V2 ONNX](lab_evidence/2026-12-04/metric3d-depth.png)

![Нормали Metric3D V2 ONNX](lab_evidence/2026-12-04/metric3d-normals.png)

![Сходство BoQ между восемью видами](lab_evidence/2026-12-04/boq-similarity.png)
