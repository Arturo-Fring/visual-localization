# UniDepth V2 Small: первый CPU-inference

Использован официальный исходник `lpiccinelli-eth/UniDepth`, коммит
`8d8cfe4c7ee15297099983607febf0d4f32eb3d6`, и вес
`lpiccinelli/unidepth-v2-vits14`, SHA256
`93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648`.
Исходник установлен в editable-режиме только в новом окружении
`.lab/envs/unidepth-v2-cpu`; прежние окружения не изменялись.
Использованы PyTorch 2.14.1+cpu и один поток. GPU не использовался.

```bash
MPLCONFIGDIR=/tmp/uirs-mpl-unidepth OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout 120s prlimit --as=4294967296 --cpu=100 -- \
  .lab/envs/unidepth-v2-cpu/bin/python examples/library/unidepth_v2_cpu.py
```

Импортируемый интерфейс: `load_cpu_model(model_dir, resolution_level=0)` и
`predict(model, rgb_uint8)` из `uirs.models.unidepth_v2`. Модель загружается
один раз. RGB — H×W×3 uint8; скрытых сетевых обращений нет. На вход подан
сохранённый кадр 224×168. Сам `infer()` автора выполняет нормализацию,
padding, resize и обратный пересчёт K. `resolution_level=0` уменьшает
внутреннее разрешение относительно основного режима автора.

В `.lab/results/unidepth-v2-small-cpu-2026-12-04/first-view.npz` сохранены
`depth` (1×1×168×224), `points` и `rays` (1×3×168×224), `confidence`,
`radius`, `intrinsics` (1×3×3), `depth_features` (1×256×28×37).
Модель сообщает метры и оптическую систему X вправо, Y вниз, Z вперёд;
это проверено только на одном виде. Загрузка заняла 2,66 с, forward
1,45 с, пик RSS 839 136 КиБ.

Сенсорная Z и истинная калибровка прочитаны **после** предсказания для
оценки: 24 162 валидных пикселя, медианная абсолютная ошибка 0,259 м,
средняя относительная 0,095. Модель оценила фокус (293,5; 289,8) px,
пересчитанная к размеру входа калибровка даёт (205,0; 205,0) px.
Расхождение фокуса требует отдельного анализа, в том числе влияния
выбора разрешения и self-prompting. Один вид не является независимым
benchmark. Числа: `lab_evidence/2026-12-04/unidepth-v2-cpu.json`.

![Глубина UniDepth V2 Small](lab_evidence/2026-12-04/unidepth-v2-depth.png)
