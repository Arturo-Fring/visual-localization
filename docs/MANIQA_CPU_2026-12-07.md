# MANIQA Koniq10k на CPU и полезность reference-кадра

## Воспроизведение

Официальные [исходники MANIQA](https://github.com/IIGROUP/MANIQA) находятся в
`.lab/sources/MANIQA` (коммит `f573d862401243c45641951a0303b8059c1c8577`,
Apache-2.0), а [авторский checkpoint](https://github.com/IIGROUP/MANIQA/releases/tag/Koniq10k)
в `.lab/downloads/maniqa-koniq10k/ckpt_koniq10k.pt` (543335435 байт,
локальный SHA256 `a207f8ab57322e6be38ff5c8d019301dc032b454bef21c3c9f9dbf7974eebff6`).
Вес и окружение не входят в Git. Отдельное `.lab/envs/maniqa-cpu` содержит
PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu, NumPy 1.26.4 и einops 0.8.1.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  .lab/envs/maniqa-cpu/bin/python examples/library/maniqa_cpu.py \
  --output .lab/results/my-maniqa --num-crops 5 my-image.png

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  .lab/envs/maniqa-cpu/bin/python examples/library/compare_maniqa_retrieval.py
MPLCONFIGDIR=/tmp/mpl-uirs .lab/envs/cpu-geometry/bin/python \
  examples/library/plot_maniqa_retrieval.py
```

`MANIQALocal` можно импортировать напрямую. Вход — RGB `uint8` с H,W≥224.
Выход — средний score, оценки отдельных crop и ViT-токены первого crop
формы `1×785×768`. Авторский код принудительно создаёт CUDA-тензор и
загружает pretrained ViT; адаптер копирует только два model-файла в
игнорируемый `.lab/derived/MANIQA-CPU`, заменяет CUDA-аккумулятор на
устройство входа и отключает предварительную загрузку ViT. Авторский
checkpoint содержит эти параметры и загружается со `strict=True`.
Оригинальный checkout не изменяется. Score обучен для субъективного
качества изображения, а не для вероятности правильной локализации.

## Фактический опыт

Из 143 reference-кадров выбрано по восемь равномерно по порядку каждого
из четырёх размеченных мест. MANIQA оценивала три воспроизводимых случайных
crop 224×224 на кадр. Модель загружена один раз. Среднее время — **8,57 с/кадр**,
пик RSS — **1,38 ГиБ** (1445444 KiB); score в диапазоне **0,478–0,714**.
На отдельном двухкадровом пилоте с пятью crop scores составили 0,641 и 0,654.
Полные оценки, вариация по crop и число верных top-1 query-сопоставлений
каждого reference: [JSON](lab_evidence/2026-12-07/maniqa-retrieval-32.json),
[график](lab_evidence/2026-12-07/maniqa-retrieval-32.png).
Промежуточные токены каждого кадра сохранены в игнорируемом
`.lab/results/maniqa-reference-32/`.

Корреляция Spearman между score и числом верных top-1 query-попаданий:
**0,191 для CosPlace**, **0,297 для EigenPlaces**. Это слабая связь;
восемь кадров каждого места и коррелированные кадры query не позволяют
оценивать значимость маленьких различий между местами. Число попаданий
взято из ранее сохранённой независимой query-оценки; query не использовался
для выбора кадров, настройки модели или score. Однако этот query уже
многократно анализировался в лаборатории и не является новым слепым test.
Одна модель и один checkpoint не дают общего вывода о методах IQA.
