"""Личный локальный эксперимент с маской по дальности. Не дополняем скрытые части."""

from base import np, out, read
from fuse import fuse, hybrid


def run(site):
    p = out / (site + "_masked")
    g = dict(np.load(p / "graph.npz"))
    keys = read(p / "keys.json")
    head = site == "head"
    ids = [
        k
        for k, (n, i) in enumerate(keys)
        if g["L"][k] == 0 and (5 <= i < 140 if head else True)
    ]
    P = g["X"][ids]
    # Вертикаль по ориентациям, горизонтальная ось по первому виду.
    up = -np.median(P[:, :3, 1], 0)
    up /= np.linalg.norm(up)
    x = P[0, :3, 0]
    x = x - up * (up @ x)
    x /= np.linalg.norm(x)
    B = np.eye(4)
    B[:3, :3] = np.stack([x, np.cross(up, x), up])
    P = B @ P
    np.savez(p / "selected.npz", ids=ids, P=P, B=B)
    print(site, "centers", np.percentile(P[:, :3, 3], [5, 50, 95], axis=0))
    mesh = fuse(p, [keys[i] for i in ids], P, 0.0025 if head else 0.005, True)
    pts = np.asarray(mesh.vertices)
    print("point bounds", np.percentile(pts, [1, 50, 99], axis=0))
    hybrid(site, 0 if head else 4)


if __name__ == "__main__":
    for site in ("head", "body"):
        run(site)
