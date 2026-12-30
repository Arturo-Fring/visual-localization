"""Мосты от независимых оценок RGB, подтверждённые поверхностью D4."""

from base import E, cv, np, out, save
from benchmark import scaled
from dense import Einv, grid, icp
from metrics import depth, score
from windows import root, sites, windows


def differences(A, B):
    t = np.linalg.inv(A) @ B
    return np.linalg.norm(t[:3, 3]), np.linalg.norm(cv.Rodrigues(t[:3, :3])[0])


def run(site):
    p = root / site
    G = dict(np.load(out / site / "graph.npz"))
    L = G["L"]
    rows = []
    for name, s, ids, seq in windows():
        if s != site:
            continue
        models = [
            scaled(name, m, ids, seq, s)[0] for m in ["pix", "vggt", "mapk", "mast"]
        ]
        for a in range(len(ids)):
            for b in range(a + 1, min(a + 4, len(ids))):
                i, j = ids[a], ids[b]
                if L[i] == L[j]:
                    continue
                seeds = [np.linalg.inv(P[a]) @ P[b] for P in models]
                A = seeds[0]
                agree = [differences(A, t) for t in seeds[1:]]
                votes = sum(d < 0.055 and r < 0.07 for d, r in agree)
                T, quality, ok = icp(grid(*seq[a]), grid(*seq[b]), A)
                v = score(depth(*seq[b]), depth(*seq[a]), Einv @ T @ E)
                u = score(depth(*seq[a]), depth(*seq[b]), Einv @ np.linalg.inv(T) @ E)
                support = min(u[0], v[0])
                e = max(u[1] or 0, v[1] or 0)
                dt, dr = differences(T, np.eye(4))
                enough = bool(
                    ok
                    and votes >= 1
                    and e < 0.045
                    and support >= 550
                    and dt < 0.16 * (b - a) + 0.04
                    and dr < 0.55 * (b - a)
                )
                rows.append(
                    {
                        "i": i,
                        "j": j,
                        "kind": "rgb",
                        "weight": 0.65,
                        "T": T,
                        "ok": enough,
                        "votes": votes,
                        "quality": quality,
                        "med": e,
                        "pixels": support,
                        "dist": dt,
                        "angle": dr,
                    }
                )
                if b == a + 1 or enough:
                    print(
                        name,
                        i,
                        j,
                        "votes",
                        votes,
                        "q",
                        round(quality, 2),
                        "cm",
                        round(e * 100, 1),
                        "n",
                        support,
                        round(dt, 2),
                        round(dr, 2),
                        enough,
                    )
    save(p / "neural.json", rows)


if __name__ == "__main__":
    for site in sites:
        run(site)
