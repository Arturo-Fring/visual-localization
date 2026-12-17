"""Общий XY и общие физические области для режимов с разной размерностью выхода."""

import json
from pathlib import Path

import numpy as np
from acquire import O, hints
from audit_drive import digest, records
from catalog import paths
from control import align
from measure import actual
from places_eval import place
from route import Planner
from score import truth, write
from transfer_audit import drives, groups


def world(key):
    p, _, mode, site = paths(key)
    frame = np.load(p / "frame.npz")
    r, t, _ = align(mode, site)
    H = np.eye(4)
    H[:3, :3] = r.T
    H[:3, 3] = t

    def pose(x, R):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = x
        return T

    table = {
        int(i): pose(x, R)
        for i, x, R in zip(frame["ids"], frame["xyz"], frame["rot"], strict=True)
    }
    if key == "joint-office":
        # Поворот мачты на 180° вокруг оценённой вертикали в точке установки.
        for idx, i in zip(groups()["target"][-40:], hints(), strict=True):
            T = table[i].copy()
            T[:3, :3] = np.diag([-1, -1, 1]) @ T[:3, :3]
            table[idx] = T
    return H, table


def run():
    t, q = truth()
    planner = Planner(key="joint-office")
    frames = {key: world(key) for key in ["joint-office", "office", "office-d"]}

    def address(p):
        H = frames["joint-office"][0]
        return place(planner, ((p - H[:2, 3]) @ H[:2, :2]))

    all_stats = {}
    for name, s in drives().items():
        rows = json.loads((O / (name + "-transfer.json")).read_text())
        y = (
            q
            if name == "hold"
            else actual(s, np.arange(0, 1800, 4) if name == "studio" else s.queries())
        )[:, :2, 3]
        assert len(y) == len(rows)
        answers = {}
        for tag in groups():
            keys = (
                ["joint-office"]
                if tag in ("joint", "target")
                else ["office-d", "office"]
            )
            for key in keys:
                H, table = frames[key]
                xy = []
                local = []
                for row in rows:
                    h = row[tag]["h"]
                    xy.append(
                        (H @ table[h["j"]] @ h["T"])[:2, 3] if h else [np.nan] * 2
                    )
                    local.append((t[h["j"]] @ h["T"])[:2, 3] if h else [np.nan] * 2)
                answers[tag + "_" + key] = np.array(xy)
                answers[tag + "_local"] = np.array(local)
        if name == "studio":
            for key in ("office", "office-d"):
                H = frames[key][0]
                out = paths(key)[1]
                for i, row in enumerate(records(out)):
                    if i % 4 == 0:
                        assert row["hash"] == digest(s.files[i])
                old = np.load(out / "profiles/base/audit.npz")
                np.testing.assert_allclose(
                    old["gt"][::4, :2] @ H[:2, :2].T + H[:2, 3], y, atol=1e-6
                )
                xy = old["xy"][::4] @ H[:2, :2].T + H[:2, 3]
                xy[~old["ok"][::4]] = np.nan
                xy[old["other"][::4] & old["ok"][::4]] = np.inf
                answers["ROOM_" + key] = xy
            root = Path(".lab/relay")
            a = np.load(root / "room_rooms.npz")
            H = frames["office"][0]
            for tag in ("fresh", "full"):
                b = np.load(root / ("transport_room-office_" + tag + ".npz"))
                h = b["h"][::4]
                ids = h[:, 0].astype(int)
                xy = (a["cams"][ids, :2] + h[:, 3:5]) @ H[:2, :2].T + H[:2, 3]
                xy[a["site"][ids] != 0] = np.inf
                xy[b["address"][::4] < 0] = np.nan
                answers["Relay_" + tag] = xy
        stat = {}
        M = np.array([address(v) for v in y])
        file = {"truth": y, "M": M}
        for tag, xy in answers.items():
            error = np.linalg.norm(xy - y, axis=1)
            pred = np.array([address(v) if np.isfinite(v).all() else -1 for v in xy])
            file[tag] = xy
            stat[tag] = {
                "n": len(y),
                "ok": (error <= 0.5).sum(),
                "tight": (error <= 0.1).sum(),
                "gross": (error > 2).sum(),
                "reject": np.isnan(error).sum(),
                "zone": (np.floor(xy / 3) == np.floor(y / 3)).all(1).sum(),
                "eligible": (M >= 0).sum(),
                "M": ((M == pred) & (M >= 0)).sum(),
                "wrong_M": ((M != pred) & (pred >= 0) & (M >= 0)).sum(),
            }
        all_stats[name] = stat
        np.savez(O / (name + "-xy.npz"), **file)
    write("transfer", all_stats)


if __name__ == "__main__":
    run()
