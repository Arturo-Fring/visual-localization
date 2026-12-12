"""Сборка только необходимых расширений SLAM в локальном каталоге."""

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

root = Path(".lab/sources").resolve()
build = Path(".lab/dust2/atlas/native").resolve()
build.mkdir(exist_ok=True)
includes = [
    str(root / "eigen"),
    str(Path(torch.__file__).resolve().parents[1] / "nvidia/cu13/include"),
]
os.environ["MAX_JOBS"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
for name, base, files in [
    (
        "lietorch_backends",
        "lietorch/lietorch",
        ["lietorch.cpp", "lietorch_gpu.cu", "lietorch_cpu.cpp"],
    ),
    (
        "mast3r_slam_backends",
        "MASt3R-SLAM/mast3r_slam/backend",
        ["gn.cpp", "gn_kernels.cu", "matching_kernels.cu"],
    ),
]:
    src = root / base
    sources = [src / "src" / f for f in files]
    # PyTorch 2.14 не экспортирует torch::linalg::linalg_norm в extension.h.
    # В локальной копии используем тот же оператор ATen.
    for i, f in enumerate(sources):
        if f.suffix == ".cu":
            sources[i] = build / f.name
            sources[i].write_text(
                f.read_text()
                .replace("torch::linalg::linalg_norm", "at::linalg_norm")
                .replace("D11.type()", "D11.scalar_type()")
            )
    load(
        name,
        list(map(str, sources)),
        extra_include_paths=includes + [str(src / "include")],
        extra_cflags=["-O1", "-g0"],
        extra_cuda_cflags=["-O2", "-allow-unsupported-compiler"],
        build_directory=str(build),
        verbose=True,
    )
