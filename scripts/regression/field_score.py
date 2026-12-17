"""Оценка двух закрытых проездов после сохранения всех ответов."""

import itertools
import json
from collections import Counter

import cv2
import networkx as nx
import numpy as np
from loris import OUT, Corridor, nearest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from score import label, write
from vision import angle
from wheel_map import ROOT, address, geometry, network, rig, route


def evaluate(rows, T, Q, world, mask, names):
    result = {}
    for mode in names:
        stats = Counter(
            {
                "n": 0,
                "ok": 0,
                "gross": 0,
                "reject": 0,
                "global_ok": 0,
                "global_gross": 0,
            }
        )
        errors = []
        for i in np.flatnonzero(mask):
            stats["n"] += 1
            r = rows[i]
            h = r.get("answers", r)[mode]
            if not h:
                stats["reject"] += 1
                continue
            j = h["j"]
            D = np.linalg.inv(Q[i]) @ T[j] @ h["T"]
            ok, bad = label(D)
            stats["ok"] += int(ok)
            stats["gross"] += int(bad)
            d, a = np.linalg.norm(D[:3, 3]), angle(D)
            stats["tight"] += int(d <= 0.1 and a <= 5)
            stats["loose"] += int(d <= 1 and a <= 30)
            errors.append([d, a])
            ok, bad = label(np.linalg.inv(Q[i]) @ world[j] @ h["T"])
            stats["global_ok"] += int(ok)
            stats["global_gross"] += int(bad)
        result[mode] = dict(stats, median=np.median(errors, axis=0) if errors else [])
    result["oracle"] = sum(
        any(label(np.linalg.inv(Q[i]) @ T[h["j"]] @ h["T"])[0] for h in rows[i]["h"])
        for i in np.flatnonzero(mask)
    )
    return result


def gt(f):
    cfg = cv2.FileStorage(str(f.base / "trans_matrix.yaml"), cv2.FILE_STORAGE_READ)
    node = cfg.getNode("trans_matrix").at(0)
    assert (
        node.getNode("parent_frame").string() == "base_link"
        and node.getNode("child_frame").string() == "d400_color_optical_frame"
    )
    x = np.loadtxt(f.base / "groundtruth.txt")
    ids = nearest(f.t, x[:, 0])
    P = np.tile(np.eye(4), (len(ids), 1, 1))
    P[:, :3, 3] = x[ids, 1:4]
    P[:, :3, :3] = Rotation.from_quat(x[ids, 4:]).as_matrix()
    return P @ node.getNode("matrix").mat(), abs(f.t - x[ids, 0])


def corridor(session=4):
    from causal import joint

    src = OUT if session == 4 else OUT.with_name(f"corridor{session}.json")
    d = json.loads(src.read_text())
    rows = d["rows"]
    f, q = Corridor(), Corridor(True, session)
    T, dt = gt(f)
    Q, dq = gt(q)
    duplicates = np.array([r["sha"] in d["hashes"] for r in rows])
    use = (dq <= 0.1) & ~duplicates
    assert dt.max() <= 0.1
    C, P = np.asarray(d["components"]), np.array(d["P"])
    world = np.linalg.inv(P[C])
    world = T[C] @ world @ P
    error = np.linalg.norm((world - T)[:, :3, 3], axis=1)
    delta = Q[:, None, :3, 3] - T[:, :3, 3]
    dist = np.linalg.norm(delta, axis=2)
    facing = Q[:, :3, 2] @ T[:, :3, 2].T
    visible = (dist <= 2) & (facing >= np.cos(np.pi / 4))
    top = np.array([r["top"] for r in rows])
    out = {
        "views": len(T),
        "queries": len(Q),
        "excluded": (~use).sum(),
        "duplicates": duplicates.sum(),
        "components": len(set(C)),
        "largest": sorted(Counter(C).values(), reverse=True)[:5],
        "lag_s": [f.lag.max(), dt.max(), dq.max()],
        "drift_m": np.percentile(error, [50, 90, 100]),
        "travel_m": [
            np.linalg.norm(np.diff(a[:, :3, 3], axis=0), axis=1).sum() for a in (T, Q)
        ],
        "near": ((dist.min(1) <= 2) & use).sum(),
        "facing": (visible.any(1) & use).sum(),
        "top": (np.take_along_axis(visible, top, axis=1).any(1) & use).sum(),
        "scores": evaluate(rows, T, Q, world, use, rows[0]["answers"]),
    }
    extra = src.with_name(src.stem + "-root.json")
    if extra.exists():
        predictions = json.loads(extra.read_text())
        augmented = [
            dict(row, answers=a) for row, a in zip(rows, predictions, strict=True)
        ]
        out["exploratory"] = evaluate(augmented, T, Q, world, use, predictions[0])
        del out["exploratory"]["oracle"]
    if use.all():
        out["filter"] = joint("corridor", d, d, (T, Q))
    write(src.stem, out)
    print(out)


def physics(rows, version):
    m = geometry(version)
    s = np.load(ROOT / "support.npz")
    controls = np.load(ROOT / "eval/controls.npz")
    assert np.array_equal(s["pairs"], controls["pairs"])
    net = network(version)
    check = {
        tuple(pair): reason
        for pair, reason in zip(s["pairs"], controls["reasons"], strict=True)
    }
    largest = max(nx.connected_components(net), key=len)
    start = next(
        i
        for i, r in enumerate(rows)
        if r["fresh"] and address(r["fresh"], m) in largest
    )
    costs = nx.single_source_dijkstra_path_length(
        net, address(rows[start]["fresh"], m), weight="length"
    )
    trip = route(start, max(costs, key=costs.get), version)
    trip["query"] = start
    path = trip["path"]
    trip["flags"] = sum(
        int(check[min(i, j), max(i, j)] != "ok") for i, j in itertools.pairwise(path)
    )
    # Все назначения из одного выбранного по ответу начала. Контроль не меняет пути.
    paths = nx.single_source_dijkstra_path(net, trip["start"], weight="length")
    verified = []
    for target, chain in paths.items():
        if target != trip["start"] and all(
            check[min(i, j), max(i, j)] == "ok" for i, j in itertools.pairwise(chain)
        ):
            verified.append(target)
    example = max(verified, key=costs.get) if verified else trip["start"]
    return {
        "reachable": len(paths) - 1,
        "verified": len(verified),
        "example": route(start, example, version),
        "reasons": Counter(s["reasons"].tolist()),
        "components": nx.number_connected_components(net),
        "largest": sorted([len(c) for c in nx.connected_components(net)], reverse=True)[
            :10
        ],
        "ok_control": Counter(
            reason
            for p, reason in zip(s["pairs"], s["reasons"].tolist(), strict=True)
            if check[tuple(p)] == "ok"
        ),
        "accepted": Counter(str(check[min(i, j), max(i, j)]) for i, j in net.edges),
        "trip": trip,
    }


def registration(version, ref):
    m = geometry(version)
    P, C = m["P"], m["C"]
    D = P.copy()
    for c in set(C):
        D[C == c] += (ref - P)[C == c].mean(0)
    e = np.linalg.norm(D - ref, axis=1)
    a, b = m["edges"].T
    local = np.linalg.norm((P - ref)[a] - (P - ref)[b], axis=1)
    return D, {
        "links": len(a),
        "bad": (local > 0.25).sum(),
        "components": len(set(C)),
        "largest": np.bincount(C)[:8],
        "centers": np.percentile(e, [50, 90, 100]),
        "good": (e <= 0.5).sum(),
        "edges": np.percentile(local, [50, 90, 100]),
    }


def dust():
    results = json.loads((ROOT / "answers.json").read_text())
    rows = results.pop("rows")
    m = dict(np.load(ROOT / "map.npz"))
    P, C = m["P"], m["C"]
    data = np.load(ROOT / "eval/input.npz")
    ref, q = data["ref"], data["q"]
    versions = ["raw", "map", "checked", "linked"]
    scans = {v: registration(v, ref) for v in versions}
    D = scans["checked"][0]
    m2 = dict(np.load(ROOT / "checked.npz"))
    C = m2["C"]
    T = np.tile(np.eye(4), (6 * len(P), 1, 1))
    T[:, :3, 3] = np.repeat(ref, 6, axis=0)
    T[:, :3, :3] = np.tile(
        np.stack([rig(j * np.pi / 3, 0.27).T for j in range(6)]), (len(P), 1, 1)
    )
    world = T.copy()
    world[:, :3, 3] = np.repeat(D, 6, axis=0)
    Q = np.tile(np.eye(4), (len(q), 1, 1))
    Q[:, :3, 3] = q[:, :3]
    Q[:, :3, :3] = np.stack([rig(*v[3:5]).T for v in q])
    idx = q[:, 5]
    stats = {}
    near = cKDTree(ref).query(q[:, :3])[1]
    bearing = np.rint(q[:, 3] * 3 / np.pi).astype(int) % 6
    support = np.load(ROOT / "stable.npy")[6 * near + bearing]
    pred = np.full((len(q), 3), np.nan)
    nodes = np.full(len(q), -1)
    for i, r in enumerate(rows):
        h = r["fresh"]
        if h:
            nodes[i] = address(h, m2)
            pred[i] = (world[h["j"]] @ h["T"])[:3, 3]
    for tag, use in [("random", idx == 0), ("pair", idx == 1), ("drive", idx >= 2)]:
        row = evaluate(rows, T, Q, world, use, ["pnp", "single", "fresh"])
        stats[tag] = dict(
            row,
            address=((near == nodes) & use).sum(),
            main=((C[nodes] == 0) & (nodes >= 0) & use).sum(),
        )
    alert = []
    for use in (support < 12, (support >= 12) & (support < 32), support >= 32):
        alert.append(evaluate(rows, T, Q, world, use & (idx == 0), ["fresh"])["fresh"])
    pair = np.flatnonzero(idx == 1).reshape(-1, 2)
    z = q[pair, 2]
    dz = abs(pred[pair, 2] - z)
    accepted = nodes[pair] >= 0
    wrong = dz > abs(pred[pair, 2] - z[:, ::-1])
    ok = np.linalg.norm(pred[pair] - q[pair, :3], axis=-1) <= 0.5
    same = C[near[pair[:, 0]]] == C[near[pair[:, 1]]]
    addressed = (nodes[pair] == near[pair]).all(1)
    results.update(
        stations=len(P),
        views=len(T),
        registration={v: s[1] for v, s in scans.items()},
        proposals=m["proposals"],
        removed=m["rejected"],
        build_s=m["seconds"],
        scores=stats,
        levels={
            "same_component": same.sum(),
            "both_addressed": addressed.sum(),
            "both_in_common_map": (addressed & same).sum(),
            "both": accepted.all(1).sum(),
            "both_half_m": ok.all(1).sum(),
            "confusion": wrong.sum(),
            "wrong_z": (dz > 1).sum(),
            "z_gap": np.percentile(z[:, 1] - z[:, 0], [0, 50, 100]),
        },
        alert=alert,
        stable=np.histogram(np.load(ROOT / "stable.npy"), [0, 12, 32, 193])[0],
        physics={v: physics(rows, v) for v in versions[1:] + ["free"]},
    )
    for report in results["physics"].values():
        trip = report["trip"]
        trip["correct_start"] = trip["start"] == near[trip["query"]]
    np.savez(ROOT / "eval/display.npz", aligned=D, nodes=nodes, near=near, pred=pred)
    write("wheel_survey", results)
    print(results)


def check():
    from hashlib import sha256

    from budget import subsets
    from score import OUT as reports
    from sequence import WEIGHTS
    from wheel_map import Wheel, WheelGuide

    def audit(name):
        return json.loads((reports / (name + ".json")).read_text())

    for q in (Wheel(True), Corridor(True), Corridor(True, 2)):
        try:
            q.depth(0)
        except PermissionError:
            continue
        raise AssertionError(q)
    for name in ("corridor", "corridor2"):
        result = audit(name)
        assert not result["excluded"] and not result["duplicates"]
        for score in result["scores"].values():
            if isinstance(score, dict):
                assert (
                    score["ok"] + score["gross"] + score["reject"] <= result["queries"]
                )
    f, q = Wheel(), Wheel(True)
    assert len(f.files) == 7026 and len(q.files) == 4580

    def hashes(paths):
        return {sha256(p.read_bytes()).digest() for p in paths}

    assert not hashes(f.files) & hashes(q.files)
    m = geometry("checked")
    g = network("checked")
    assert all(m["C"][a] == m["C"][b] for a, b in g.edges)
    for name, ids in subsets(np.load(ROOT / "stable.npy")).items():
        assert len(set(ids)) == len(ids) == f.n * {"three": 3, "six": 6}.get(name, 4)
    guide = WheelGuide(json.loads(WEIGHTS.read_text())["all"])
    trip = guide.step(q.rgb(8), 0.5, 442)
    assert trip["start"] == 538
    assert (
        trip["path"]
        == route(8, 442)["path"]
        == audit("wheel_survey")["physics"]["checked"]["example"]["path"]
    )
    assert guide.step(np.zeros((360, 480, 3), np.uint8), 2, 442)["reason"] == "unknown"
    assert (
        route(8, int(np.flatnonzero(m["C"] != m["C"][538])[0]))["reason"]
        == "disconnected"
    )
    control = np.load(ROOT / "eval/controls.npz")
    labels = {
        tuple(pair): reason
        for pair, reason in zip(control["pairs"], control["reasons"], strict=True)
    }
    assert all(
        labels[min(i, j), max(i, j)] == "ok"
        for i, j in itertools.pairwise(trip["path"])
    )
    assert audit("causal")["relay"]["filter"]["ok"] == 441
    assert audit("fallback")["studio4"]["new"][0] == 409
    print("Проверены доступ, дубли, варианты банка, отказ, путь RGB и все его рёбра.")


if __name__ == "__main__":
    import sys

    {
        "corridor": corridor,
        "corridor2": lambda: corridor(2),
        "dust": dust,
        "check": check,
    }[sys.argv[1]]()
