#!/usr/bin/env bash
# Устаревшие скрипты используют модули с совпадающими именами.
set -eu
bash scripts/relay/run.sh graph-effect check
source scripts/transfer/env.sh
"$C" - <<'PY'
from pathlib import Path
from unittest.mock import patch
import json
from score_graph import summarize
for split in ["test","repeat"]:
    with patch.object(Path,"write_text") as writer:
        summarize(split)
        writer.assert_called_once()
        data=json.loads(writer.call_args.args[0])
    saved=json.loads(Path("docs/lab_evidence/dust2-lattice",split+".json").read_text())
    assert data==saved
    print(split,"совпало")
PY
source scripts/dust2_atlas/env.sh
"$G" scripts/dust2_anchor/test_anchor.py
"$C" "$S/check_motion.py"
for s in mid court vault;do MOTION_ROOT=$B/$s "$C" "$T/check.py";done
bash scripts/dust2_topology/run.sh test
bash scripts/dust2_field/run.sh test
python3 scripts/dust2_field/summary_field.py
python3 scripts/dust2_lattice/summary.py
