"""Одинаковые треки и старт PGO. Отделяем канал глубины от линеаризации рёбер."""

import numpy as np
from bundle import edge_jacobian, optimize
from evaluate import align
from infer import Policy
from measure import actual
from rigid import adj, pose
from scipy.spatial.transform import Rotation
from score import write
from sensors import B, Sensor


def check():
    rng = np.random.default_rng(42)
    maximum = 0
    for scale in [0, 1e-5, 0.2, 0.8]:
        D = pose(rng.normal(size=3), rng.normal(size=3))
        E = pose(scale * rng.normal(size=3), rng.normal(size=3))

        def residual(e):
            return np.r_[e[:3, 3], Rotation.from_matrix(e[:3, :3]).as_rotvec()]

        def test(delta, D=D, E=E):
            a, b = delta.reshape(2, 6)
            return residual(
                np.linalg.inv(pose(a[3:], a[:3]))
                @ D
                @ pose(b[3:], b[:3])
                @ np.linalg.inv(D)
                @ E
            )

        numeric = np.stack(
            [(test(d) - test(-d)) / 2e-6 for d in np.eye(12) * 1e-6], axis=1
        )
        J = edge_jacobian(residual(E)[None])[0] @ np.c_[-np.eye(6), adj(D)]
        maximum = max(maximum, abs(J - numeric).max())
    assert maximum < 1e-7
    return maximum


def compare(site, intervention=False):
    g = Policy(B / site)
    m = g.map
    for _, _, h in g.links.edges(data=True):
        h["T"] = np.array(h["T"])
    roots = np.unique(m["component"], return_index=True)[1]
    obs = m["obs"]
    i, j = obs[:, :2].astype(int).T
    P = m["poses"]
    K = m["K"]
    p = np.c_[obs[:, 2:4], np.ones(len(obs))] @ np.linalg.inv(K).T * obs[:, 4:]
    x = np.zeros_like(m["xyz"])
    np.add.at(x, j, (P[i, :3, :3] @ p[:, :, None])[:, :, 0] + P[i, :3, 3])
    x /= np.bincount(j)[:, None]
    truth = actual(Sensor(site), m["ids"])
    use = m["component"] == 0

    def report(Q):
        diff = align(Q[use], truth[use])[:, :3, 3] - truth[use, :3, 3]
        return np.percentile(np.linalg.norm(diff, axis=1) * 100, [50, 90])

    out = {
        "n": use.sum(),
        "pgo": report(P),
        "legacy": report(m["ba"]),
        "tracks": len(x),
    }
    if intervention:
        # Контрфактические измерения. Этот режим запрещён при построении рабочей карты.
        Y = align(truth, P)
        xyz = np.zeros_like(x)
        np.add.at(xyz, j, (Y[i, :3, :3] @ p[:, :, None])[:, :, 0] + Y[i, :3, 3])
        xyz /= np.bincount(j)[:, None]
        camera = (Y[i, :3, :3].transpose(0, 2, 1) @ (xyz[j] - Y[i, :3, 3])[:, :, None])[
            :, :, 0
        ]
        ideal = np.c_[
            camera[:, :2] * K.diagonal()[:2] / camera[:, 2:] + K[:2, 2], camera[:, 2]
        ]
        err = obs[:, 2:] - ideal
        out["abs_uvz"] = np.percentile(abs(err), [50, 90, 99], axis=0)
        out["obs"] = len(obs)
        out["behind"] = int((ideal[:, 2] <= 0).sum())
        # Смещение относительно центра в направлении движения изображения между видами.
        mean_uv = np.zeros((len(x), 2))
        np.add.at(mean_uv, j, ideal[:, :2])
        shift = ideal[:, :2] - mean_uv[j] / np.bincount(j)[j, None]
        mag = np.linalg.norm(shift, axis=1)
        use_shift = mag > 10
        along = np.sum(err[:, :2] * shift, axis=1) / np.maximum(mag, 1.0)
        out["along_px"] = np.percentile(along[use_shift], [10, 50, 90])
        out["fraction_inward"] = (along[use_shift] < 0).mean()
        cases = {
            "ideal": ideal,
            "pixels": ideal + err * [1, 1, 0],
            "depth": ideal + err * [0, 0, 1],
            "real": obs[:, 2:],
            "reverse": ideal - err,
        }
        for seed in range(3):
            rng = np.random.default_rng(seed)
            cases[f"flip_track_{seed}"] = (
                ideal + err * rng.choice([-1, 1], (len(x), 1))[j]
            )
            cases[f"flip_ray_{seed}"] = ideal + err * rng.choice([-1, 1], (len(obs), 1))
        for key, z in cases.items():
            Q, _ = optimize(g.links, P, K, roots, np.c_[obs[:, :2], z], x, exact=True)
            out[key] = report(Q)
        print(site, out, flush=True)
        return out
    for key, depth, mask in [
        ("exact", True, np.ones(len(x), bool)),
        ("rgb", False, np.ones(len(x), bool)),
        ("long_tracks", True, np.bincount(j) >= 3),
        ("pairs", True, np.bincount(j) == 2),
    ]:
        trace = []
        sub = obs[mask[j]].copy()
        sub[:, 1] = np.cumsum(mask)[sub[:, 1].astype(int)] - 1
        Q, _ = optimize(
            g.links, P, K, roots, sub, x[mask], exact=True, use_depth=depth, trace=trace
        )
        out[key] = {
            "n": mask.sum(),
            "cm": report(Q),
            "cost": [trace[0][2], trace[-1][2]],
        }
    print(site, out, flush=True)
    return out


if __name__ == "__main__":
    import sys

    if "intervene" in sys.argv:
        write("intervene", {s: compare(s, True) for s in ("apartment_0", "office")})
        sys.exit()
    write(
        "factors",
        {
            "max_error": check(),
            "maps": {
                s: compare(s) for s in ["chess", "1_room", "apartment_0", "office"]
            },
        },
    )
