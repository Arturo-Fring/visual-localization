"""Оценить собственные PNG/JPEG через локальный MUSIQ SPAQ SavedModel."""

from pathlib import Path
import argparse
import json
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from uirs.models.musiq_spaq import MusiqSpaq
from uirs.research.resources import require_memory_headroom


def main() -> None:
    """Сохранить score, время и RAM отдельно для каждого изображения."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    require_memory_headroom(min_available_gib=4.0, min_swap_free_gib=1.0)
    model = MusiqSpaq(ROOT / ".lab/downloads/kagglehub/models/google/musiq/tensorFlow2/spaq/1")
    rows = []
    for path in args.images:
        start = perf_counter()
        rows.append({"image": str(path), "score": model.score_file(path),
                     "seconds": perf_counter() - start})
    report = {"model": "google/musiq TensorFlow2 spaq/1",
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "images": rows,
              "limitation": "Качество изображения не является полезностью для локализации"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
