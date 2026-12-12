"""Досъёмка с учётом видимой части восстановленного пола в секторе."""

import numpy as np
from frame import HALF, H, Map
from viewpoints import greedy, kernel


def roles(mask, points, span=6 * HALF):
    """Форма окрестности по связным секторам проезда и направлениям продолжения."""
    from frame import CELL
    from scipy import ndimage as nd

    result = []
    size = round(span / CELL)
    y, x = np.mgrid[-size : size + 1, -size : size + 1]
    d = np.hypot(y, x)
    theta = np.arctan2(x, y)
    arr = np.pad(mask, size)
    for i, j in points:
        box = arr[i : i + 2 * size + 1, j : j + 2 * size + 1]
        l, _ = nd.label(box & (d <= size))
        local = (l == l[size, size]) & box if l[size, size] else np.zeros_like(box)
        shell = (d >= size - 2) & local
        comp, n = nd.label(shell, structure=np.ones((3, 3)))
        exits = []
        for t in range(1, n + 1):
            sector = theta[comp == t]
            if len(sector) * CELL / 2 < HALF:
                continue
            exits.append(np.angle(np.exp(1j * sector).mean()))
        frac = local.sum() / (d <= size).sum()
        if not local.any():
            kind = "outside"
        elif frac >= 0.70:
            kind = "open"
        elif len(exits) > 2:
            kind = "junction"
        elif len(exits) == 2:
            kind = "turn" if np.cos(exits[0] - exits[1]) > -np.sqrt(0.5) else "corridor"
        elif len(exits) == 1:
            kind = "end"
        else:
            kind = "enclosed"
        result.append((kind, float(frac), len(exits)))
    return result


def design():
    a = np.load(H / "shots.npz")
    m = Map()
    x = a["grid"]
    b = a["heading"]
    full = a["coverage"]
    grid = kernel(x, x, b, b)
    # Чем длиннее открытый сектор, тем больше потенциальных точек наблюдения.
    angles = b[:, None] + np.deg2rad(np.linspace(-40, 40, 17))
    direction = np.stack([np.cos(angles), np.sin(angles)], axis=2)
    terrain = np.load(H / "terrain.npz")
    visible = terrain["visible"] | (terrain["dist"] < 0.4)
    seen = np.ones(angles.shape, bool)
    benefit = np.zeros(angles.shape)
    for r in np.arange(0.3, 5.1, 0.1):
        ij = m.cell(x[:, None] + direction * r)
        seen &= ((ij >= 0) & (ij < m.shape)).all(2)
        seen &= visible[tuple(np.clip(ij, 0, np.array(m.shape) - 1).transpose(2, 0, 1))]
        benefit += r * seen
    weight = benefit.mean(1)
    pick, gain = greedy(grid, full, int(a["budget"]), weight / weight.mean())
    station = np.argmin(
        ((m.xyz[m.anchor, :2][None] - x[pick, None]) ** 2).sum(2), axis=1
    )
    np.savez(
        H / "sight.npz",
        station=station,
        ids=m.ids[m.anchor][station],
        turn=np.angle(np.exp(1j * (b[pick] - m.angle()[m.anchor][station]))),
        angle=b[pick],
        gain=gain,
        weight=weight,
        pick=pick,
    )


if __name__ == "__main__":
    design()
