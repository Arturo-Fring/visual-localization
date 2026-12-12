"""Исходники и сохранённые результаты симуляции."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("DUST2_CODE_ROOT", HERE.parents[1]))
LAB = Path(os.environ.get("DUST2_LAB_ROOT", CODE))
BASE = Path(os.environ.get("DUST2_ROUTES", LAB / ".lab/dust2/routes"))
DATA = Path(os.environ.get("DUST2_REFINEMENT", LAB / ".lab/dust2/refinement"))
OUT = Path(os.environ.get("DUST2_STUDY", LAB / ".lab/dust2/study"))
sys.path[:0] = [str(CODE/"scripts/dust2_routes"), str(CODE/"scripts"), str(CODE)]
