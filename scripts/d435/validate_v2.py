"""Проверка изоляции запросов, метрических трансформаций и масок проходимости."""

from base import E, groups, np, out, read, save
from diagnose_v2 import rows
from metrics import depth
from scipy import ndimage as nd
from visibility import clean, visibility
from windows import root, sites


def hashes(s):
    return {r["rgb_original_hash"] for r in rows(out / s / "frames.csv")}


def check():
    dev = ["query_01", "stereo_query"]
    train = set.union(*(hashes(s) for site in sites for s in groups[site]))
    assert train.isdisjoint(set.union(*(hashes(s) for s in dev)))
    assert len(rows(root / "windows.csv")) == 480
    for s in sites:
        p = root / s
        keys = read(out / s / "keys.json")
        assert {n for n, i in keys} == set(groups[s])
        g = dict(np.load(p / "aug.npz"))
        ids = np.flatnonzero(g["L"] == 0)
        assert len(keys) == 600 and np.isfinite(g["X"]).all()
        np.testing.assert_allclose(np.linalg.det(g["X"][:, :3, :3]), 1, atol=1e-5)
        assert len(list((p / "masks").glob("*.npy"))) >= len(ids)
        assert all((p / "masks" / f"{j}.npy").exists() for j in ids)
        used = {
            tuple(sorted(ij))
            for f in ("pilot", "dense", "aug")
            for ij in np.load(p / f"{f}.npz")["pairs"]
        }
        for r in rows(p / "indirect.csv"):
            assert (int(r["i"]), int(r["j"])) not in used
        o = dict(np.load(p / "observed.npz"))
        free = o["state"] == 1
        assert (o["ray"][:, free] >= 2).all() and (o["hits"][:, free].sum(0) >= 2).all()
        assert not (o["blocks"][free] > 0).any()
        assert (o["regions"][~free] < 0).all()
        possible = nd.minimum_filter(
            free, size=2 * int(o["k"]) + 1, mode="constant", cval=0
        )
        assert np.all((o["labels"] < 0) | possible)
        print(
            s, "survey", len(ids), "no direct controls, no unknown cells in footprint"
        )
        assert (root / f"{s}.rrd").stat().st_size > 10000
        assert (p / "stable.ply").stat().st_size > 10000
    for n in dev:
        with np.load(root / n / "features" / "0.npz") as f:
            assert set(f.files) == {"s", "x", "sd", "xd", "vec"}
    for t in ["s", "x", "rp"]:
        stream = read(root / f"{t}_all_full.json")
        assert len(stream) == 1295
        losses = read(root / f"{t}_all_loss.json")
        assert sum(r["blank"] for r in losses) == 60 and not any(
            r["answer"] for r in losses if r["blank"]
        )
    for t in ["rgbd", "multi", "blend"]:
        for r in read(root / f"{t}.json"):
            if r["answer"]:
                assert all(abs(int(j) - int(r["ref"])) > 2 for _, j in r["icp"])
                assert len(r["icp"]) >= 2
    print("RGB survey/development hashes disjoint, streams and exclusions OK")


def occlusion():
    for s in sites:
        keys = read(out / s / "keys.json")
        g = dict(np.load(root / s / "aug.npz"))
        P = g["X"] @ E
        examples = []
        for j in range(10, 590, 24):
            if (
                len({keys[i][0] for i in range(j - 2, j + 3)}) != 1
                or g["L"][j - 2 : j + 3].any()
            ):
                continue
            raw = depth(*keys[j])
            z = clean(raw)
            mask = np.zeros(z.shape, bool)
            mask[170:310, 250:390] = True
            mask &= z > 1
            if mask.sum() < 1000:
                continue
            near = [
                (depth(*keys[k]), np.linalg.inv(P[k]) @ P[j])
                for k in (j - 2, j - 1, j + 1, j + 2)
            ]
            original = visibility(z, near)[0] & mask
            if original.sum() < 1000:
                continue
            # Имитация временного препятствия на 0,7 м только в оперативной памяти.
            modified = raw.copy()
            modified[mask] = 0.7
            keep = visibility(clean(modified), near)[0]
            blocked = []
            for e, t in near[:2]:
                occluded = e.copy()
                occluded[occluded > 0.7] = 0.7
                blocked.append((occluded, t))
            hidden = visibility(z, blocked + near[2:])[0]
            examples.append(
                [
                    int(original.sum()),
                    int((original & keep).sum()),
                    int((original & hidden).sum()),
                ]
            )
        print(
            s,
            "transient examples / original / inserted kept / partially occluded kept",
            len(examples),
            np.sum(examples, 0),
        )
        save(root / s / "transient.json", examples)


if __name__ == "__main__":
    check()
    occlusion()
