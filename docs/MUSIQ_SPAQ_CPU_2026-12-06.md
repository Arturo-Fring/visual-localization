# MUSIQ SPAQ: практический CPU-запуск

Исходный авторский JAX checkpoint `spaq_ckpt.npz` сохранён и зарегистрирован отдельно. Его код требует старые JAX/Flax. Для рабочего пилота загружен **официальный TensorFlow2 SavedModel** `google/musiq/tensorFlow2/spaq/1` через KaggleHub. Файл `saved_model.pb` размером 221 131 781 байт зарегистрирован с локальным SHA256 `d273b8cfaf9dd601fc3988468e7a42091c4dc3af7077e082a31d9fbff868157a`; опубликованный upstream SHA не обнаружен, паритет с NPZ не заявлен.

Отдельное окружение `.lab/envs/musiq-tf-cpu` использует TensorFlow CPU 2.18.1. Импортируемый компонент: `uirs.models.musiq_spaq.MusiqSpaq`. Пример принимает произвольные PNG/JPEG и передаёт исходные байты в авторскую сигнатуру, без собственного изменения размера:

```bash
TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 \
TF_NUM_INTEROP_THREADS=1 timeout 90s \
.lab/envs/musiq-tf-cpu/bin/python examples/library/musiq_spaq_cpu.py \
.lab/results/musiq-my-images.json /absolute/path/to/first.png /absolute/path/to/second.png
```

На четырёх видах Small House получены score **58,06; 64,34; 67,58; 68,63** по шкале технического качества SPAQ 0–100. Первый вызов занял 6,38 с с компиляцией XLA, следующие — 1,33–1,36 с. Пиковый RSS процесса — 4 514 756 KiB (4,31 GiB); после завершения swap хоста оставался частично занят, поэтому следующую тяжёлую модель не запускали одновременно. Полные времена и пути: `docs/lab_evidence/2026-12-06/musiq-spaq-cpu.json`; график: `musiq-spaq-scores.png`.

Score качества не измеряет геометрическое покрытие, повторяемость признаков или пользу кадра для локализации. Нет независимого сравнения на query. SavedModel выдаёт только scalar score; внутренние attention и patch-токены этой опубликованной сигнатурой не предоставляются.
