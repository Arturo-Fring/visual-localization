"""Ограниченный CPU-forward Metric3D V2 Small ONNX на одном сохранённом RGB."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.research.resources import require_memory_headroom


def run() -> dict:
    """Проверить контракт выходов без утверждения метрической точности."""
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    limit = 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    model = ROOT / ".lab/downloads/metric3d-v2-small-onnx/onnx/model_fp16.onnx"
    capture = ROOT / ".lab/queue/house-camera-dense-geometry/attempt-1796067457959691478/capture"
    row = json.loads((capture / "observations.json").read_text())[0]
    image = Image.open(capture / row["rgb"]).convert("RGB").resize((224, 224))
    values = np.asarray(image, dtype=np.float16) / np.float16(255)
    input_tensor = np.transpose(values, (2, 0, 1))[None]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    started = perf_counter()
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    load_seconds = perf_counter() - started
    started = perf_counter()
    outputs = session.run(None, {"pixel_values": input_tensor})
    run_seconds = perf_counter() - started
    depth = outputs[0][0].astype(np.float32)
    normals = np.transpose(outputs[1][0].astype(np.float32), (1, 2, 0))
    confidence = outputs[2][0].astype(np.float32)
    evidence = ROOT / "docs/lab_evidence/2026-12-04"
    for label, values in (("depth", depth), ("confidence", confidence)):
        low, high = np.percentile(values[np.isfinite(values)], [2, 98])
        scaled = np.clip((values - low) * 255 / max(high - low, 1e-6), 0, 255)
        Image.fromarray(scaled.astype(np.uint8)).save(evidence / f"metric3d-{label}.png")
    Image.fromarray(np.clip((normals + 1) * 127.5, 0, 255).astype(np.uint8)).save(
        evidence / "metric3d-normals.png")
    report = {"model": "onnx-community/metric3d-vit-small",
              "input": "224x224 RGB scaled to [0,1]; official processor parity not checked",
              "provider": session.get_providers(), "load_seconds": load_seconds,
              "run_seconds": run_seconds,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "outputs": [{"name": item.name, "shape": list(value.shape),
                           "min": float(np.min(value)), "max": float(np.max(value))}
                          for item, value in zip(session.get_outputs(), outputs)],
              "limitations": "Функциональный forward; preprocessing и метрический масштаб не валидированы."}
    destination = ROOT / "docs/lab_evidence/2026-12-04/metric3d-onnx-probe.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
