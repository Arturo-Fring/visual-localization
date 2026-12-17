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
