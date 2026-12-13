"""Авторский фильтр Xu20Topo на SALAD, общая нормировка по четырём независимым обходам."""

import sys
import time
from types import SimpleNamespace

import numpy as np
from adapt import refs
from scipy.sparse import block_diag
from workspace import KNOWN, ROOT, clips, sites

sys.path.insert(0, str(ROOT / "TopometricLoc/topometricloc"))
from models.xu20topo import Localization, create_transition_matrix


def run(root, split):
    # Значения из params/xu20topo.yaml в ревизии 4af72d8.
    params = {
        "motion": {"lower": -2, "upper": 10},
        "measurement": {"delta": 5.0},
        "other": {"convergence_window": 6},
    }
    embeddings = []
    blocks = []
    for s in KNOWN:
        h = root / "topology" / s
        embeddings.append(np.load(h / "ref_salad.npy"))
        ids = np.load(h / "frame.npz")["ids"]
        cut = len(list((ROOT / "atlas" / s / "rgb").glob("*.png"))) // 2
        for n in ((ids < cut).sum(), (ids >= cut).sum()):
            blocks.append(create_transition_matrix(int(n), **params["motion"]))
    bank = np.vstack(embeddings)
    table = refs(root)
    loc = Localization(params, SimpleNamespace(N=len(bank), glb_des=bank))
    # Нет перехода из последнего кадра Office в первый кадр Replica.
    loc.E = block_diag(blocks, format="csc")
    descriptions = {
        s: np.load(ROOT / split / s / "appearance.npz")["vec"] for s in sites(split)
    }
    answers = []
    times = []
    for clip in clips(split):
        for j, (s, i) in enumerate(clip):
            t = time.perf_counter()
            q = descriptions[s][i]
            if j:
                loc.update(None, None, q)
            else:
                loc.init(q)
            k = int(loc.belief.argmax())
            # В базовом check_convergence последний элемент зарезервирован для off-map.
            # У xu20topo этого состояния нет. Читаем максимум всех опор.
            answers.append(table[k])
            times.append(1000 * (time.perf_counter() - t))
    assert np.isfinite(loc.belief).all()
    np.savez(root / split / "xu20.npz", answers=answers, ms=times)
    print(split, np.percentile(times, [50, 95]), flush=True)


if __name__ == "__main__":
    for split in sys.argv[2:]:
        run(ROOT / sys.argv[1], split)
