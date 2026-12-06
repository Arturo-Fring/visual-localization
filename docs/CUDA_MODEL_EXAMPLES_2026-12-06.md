# Pi3, Pi3X, VGGT и SelaVPR: подготовка отдельных хостовых запусков

Официальные исходники находятся в игнорируемых Git каталогах `.lab/sources/Pi3` (`a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99`), `.lab/sources/VGGT` (`a288dd0f14786c93483e45524328726ab7b1b4ce`) и `.lab/sources/SelaVPR` (`1790145001a46ca288a73aadec394907f83ef5be`). Воспроизведение исходников: `bash scripts/lab_acquire_cuda_sources.sh`; существующая отличающаяся ревизия не перезаписывается. Для каждого проекта создано отдельное окружение `.lab/envs/{pi3,vggt,selavpr}-cuda` с PyTorch 2.10.0+cu128. Воспроизведение установки: `bash scripts/lab_install_cuda_model_envs.sh`. Веса уже зарегистрированы централизованно, без копий в Git.

Проверены импорты авторских классов, структура checkpoint и запуск `--check-only` на сохранённом RGB. Это **не подтверждает inference**. `nvidia-smi` внутри sandbox не имеет доступа к драйверу; CUDA-запуск остановлен до чтения весов. На хосте сначала закрыть прочие тяжёлые процессы и проверить:

```bash
cd ~/uirs/research-lab
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
free -h
.lab/envs/pi3-cuda/bin/python -c 'from uirs.research.gpu_preflight import require_cuda; print(require_cuda(10, 5.5))'
```

Каждый пример принимает собственный RGB. Для первого прогона использовать **одну модель и два кадра**; не запускать их параллельно. Примеры сохраняют все тензорные выходы, доступные через публичный `forward`, в NPZ под `.lab/results/`:

```bash
IMG_A=.lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/views/grid_h0_r1_c1/rgb.png
IMG_B=.lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture/views/grid_h0_r2_c2/rgb.png
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 180s .lab/envs/pi3-cuda/bin/python examples/library/pi3_cuda.py pi3 .lab/results/pi3-host.npz "$IMG_A" "$IMG_B"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 180s .lab/envs/pi3-cuda/bin/python examples/library/pi3_cuda.py pi3x .lab/results/pi3x-host.npz "$IMG_A" "$IMG_B"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 180s .lab/envs/vggt-cuda/bin/python examples/library/vggt_cuda.py .lab/results/vggt-host.npz "$IMG_A" "$IMG_B"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 180s .lab/envs/selavpr-cuda/bin/python examples/library/selavpr_cuda.py "$IMG_A" .lab/results/selavpr-host.npz
```

Перед Pi3 требуется ≥10 GiB доступной RAM и ≥5,5 GiB свободной VRAM; Pi3X — ≥12/7 GiB; VGGT — ≥10/7 GiB; SelaVPR — ≥8/5 GiB. Пороги — осторожные условия начала, а не гарантия вместимости. Если память хоста ниже, примеры завершаются до загрузки весов. При системных Xid, росте swap, заметной задержке интерфейса или потере связи с `nvidia-smi` прекратить пилот. После каждого запуска измерить RAM, VRAM и `journalctl -k -b | rg 'NVRM|Xid|oom'`; запуск следующей модели допустим лишь после освобождения ресурсов. Драйверы и системные пакеты не меняются.

Pi3 и Pi3X принимают RGB в [0,1] после изменения размера до кратного 14; без геометрического якоря их точки и перенос не объявлены метрическими. VGGT использует авторский preprocessing и сохраняет depth, pointmap, confidence и итерации pose encoding; pose encoding не является готовой SE(3)-матрицей. SelaVPR сохраняет глобальный вектор и плотную локальную карту 224×224-предобработки, без геометрической позы. Фактические формы, координатные соглашения и численная корректность GPU-выходов подлежат проверке после первого успешного запуска.
