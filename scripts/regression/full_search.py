"""После раскрытия. SALAD на всех 852 ID, контроль смеси разных поисков при K=8."""

import json

import numpy as np
from acquire import D, O
from paired import attempt, banks, features, ref, sensors, winner


def replay():
    ids = banks()["joint"]
    vectors = {}
    for path in [D / "appearance.npz", O / "odd.npz"]:
        with np.load(path) as a:
            vectors.update(zip(a["ids"], a["vec"], strict=True))
    index = np.stack([vectors[i] for i in ids]).astype("f")
    f, extra, q = sensors()
    refs = {i: ref(f, extra, i) for i in ids}
    rows = json.loads((O / "trials.json").read_text())["rows"]
    output = []
    for i, vec in enumerate(np.load(O / "salad.npz")["vec"]):
        p, d, _ = features(q, i, "xfeat")
        vs = rows[i]["trials"]
        cache = {
            e["id"]: e
            for name in ("joint", "graph", "salad", "both", "first")
            for e in vs[name]
        }
        order = list(map(int, ids[np.argsort(-(index @ vec))[:8]]))
        for j in order:
            if j not in cache:
                cache[j] = attempt(refs[j], p, d, q.K, "xfeat")
        base = [h["id"] for h in vs["joint"]]
        extra_ids = [j for j in order if j not in base]
        mixed = list(dict.fromkeys(base[:4] + order + base[4:]))[:8]
        output.append(
            {
                "salad": [cache[j] for j in order],
                "mixed": [cache[j] for j in mixed],
                "fallback": vs["joint"]
                + ([] if winner(vs["joint"]) else [cache[j] for j in extra_ids]),
            }
        )
    (O / "full-search.json").write_text(json.dumps(output))


if __name__ == "__main__":
    replay()
