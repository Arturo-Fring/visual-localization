# Минимальная проверка GPU на хосте

Из текущего sandbox `nvidia-smi` не связывается с драйвером, поэтому
CUDA-тест здесь не выполнялся. Для ручного запуска **на хосте**, когда
доступно 4 ГиБ RAM и 1 ГиБ swap:

```bash
cd ~/uirs/research-lab
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
timeout 20s .venv/bin/python scripts/lab_gpu_minimal.py | tee /tmp/uirs-gpu-minimal.json
journalctl -k --since '5 minutes ago' --no-pager | rg -i 'NVRM|Xid|oom' || true
```

Перед запуском проверьте, что `.venv/bin/python` действительно содержит
CUDA-версию PyTorch; скрипт сам остановится, если CUDA недоступна.
Он выделяет только 1024 `float32` на GPU и записывает RAM/VRAM до и
после операции. Если `nvidia-smi` не работает уже до запуска, тест не
выполнять. При новом NVRM/Xid, давлении на RAM или задержке интерфейса
остановиться и сохранить журнал. Драйверы и окружения не изменяются.
