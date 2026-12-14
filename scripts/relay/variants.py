"""Идентичные измерения на всех вариантах проверки причинных связей."""

import sys

import cv2
from transport_run import inputs, run, scenario

CONFIG = {
    "raw": {"mode": "raw"},
    "pair": {"mode": "pair"},
    "unique": {"mode": "unique"},
    "gap": {"mode": "gap"},
    "single": {"count": 1},
    "veto": {"mode": "veto"},
    "full": {},
    "fresh": {"mode": "fresh"},
    "fresh1": {"mode": "fresh", "count": 1},
    "fresh_veto": {"mode": "fresh_veto"},
}
if __name__ == "__main__":
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        data = inputs(name)
        env = scenario(name)
        for key, opts in CONFIG.items():
            run(name, env, data, variant=key, **opts)
