"""Проверки геометрии, разделения выборок и комплектности артефактов."""

from base import D, E, csv, cv, groups, lift, np, out, project, read, transform
from edges import matrix, refine, rigid
from metrics import score


def geometry():
    p = np.random.default_rng(42).uniform([-0.4, -0.3, 0.5], [0.4, 0.3, 2], (90, 3))
    np.testing.assert_allclose(lift(project(p, D), p[:, 2]), p, atol=1e-10)
    np.testing.assert_allclose(
        transform(np.linalg.inv(E), transform(E, p)), p, atol=1e-10
    )
    t = matrix(cv.Rodrigues(np.array([0.14, -0.07, 0.05]))[0], [0.01, -0.05, 0.08])
    q = transform(t, p)
    np.testing.assert_allclose(matrix(*rigid(q, p)), t, atol=1e-9)
    seed = t.copy()
    seed[:3, :3] = cv.Rodrigues(np.array([0.142, -0.068, 0.049]))[0]
    np.testing.assert_allclose(refine(seed, q, p), t, atol=1e-7)
    d = np.ones((480, 640))
    assert score(d, d, np.eye(4)) == (4800, 0.0, 1.0)


def artifacts():
    for a in read(out / "inventory.json"):
        assert a["files"] == a["good"] + len(a["bad"])
        if a["good"]:
            folder = out / a["name"]
            assert (folder / "sheet.jpg").stat().st_size > 0
            assert (
                len(list(csv.DictReader((folder / "frames.csv").open()))) == a["good"]
            )
    for site, names in groups.items():
        p = out / site
        assert (out / (site + ".rrd")).stat().st_size > 0
        if site in ["head", "body"]:
            p = out / (site + "_masked")
            assert (p / (site + ".glb")).read_bytes()[:4] == b"glTF"
        else:
            assert (p / "surface.ply").stat().st_size > 0
            assert (p / "independent.csv").exists()
        keys = read(p / "keys.json")
        assert {k[0] for k in keys} == set(names)
        assert not any("query" in k[0] for k in keys)
        g = dict(np.load(p / "graph.npz"))
        assert len(keys) == len(g["X"]) and np.isfinite(g["X"]).all()
        np.testing.assert_allclose(np.linalg.det(g["X"][:, :3, :3]), 1, atol=1e-5)
        assert (
            g["L"][g["pairs"][g["mask"]][:, 0]] == g["L"][g["pairs"][g["mask"]][:, 1]]
        ).all()
        print(site, len(keys), int(sum(g["L"] == 0)))
    assert len(list(csv.DictReader((out / "stereo.csv").open()))) == 8


if __name__ == "__main__":
    geometry()
    artifacts()
