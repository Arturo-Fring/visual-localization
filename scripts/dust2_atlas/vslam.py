"""Авторские подкарты и SL(4) VGGT-SLAM в пакетном режиме без GUI и SALAD."""

import ast
import itertools
import sys
import types
from pathlib import Path

import numpy as np
from common import D


def core():
    # Изменяется только набор импортов. Без просмотрщика, Open3D и загрузки
    # дополнительных моделей извлечения петель. Формулы и методы авторские.
    root = Path(".lab/sources/VGGT-SLAM")
    sys.path[:0] = [
        str(root),
        ".lab/sources/VGGT_SPARK",
        ".lab/dust2/atlas/lib",
        ".lab/dust2/atlas/deps",
    ]
    import vggt_slam

    for name in ["scale_solver", "map", "submap", "solver"]:
        file = root / "vggt_slam" / f"{name}.py"
        tree = ast.parse(file.read_text())
        excluded = {
            "open3d",
            "vggt_slam.viewer",
            "vggt_slam.loop_closure",
            "vggt_slam.frame_overlap",
        }
        tree.body = [
            s
            for s in tree.body
            if not (
                isinstance(s, ast.Import)
                and s.names[0].name in excluded
                or isinstance(s, ast.ImportFrom)
                and s.module in excluded
            )
        ]
        m = types.ModuleType(f"vggt_slam.{name}")
        sys.modules[m.__name__] = m
        setattr(vggt_slam, name, m)
        exec(compile(tree, str(file), "exec"), m.__dict__)  # noqa: S102
    from vggt_slam.solver import GraphMap, PoseGraph, Solver

    solver = Solver.__new__(Solver)
    solver.init_conf_threshold = 50
    solver.graph = PoseGraph()
    solver.map = GraphMap()
    return solver


def run(limit=None, loops=False):
    from closures import attach

    seen = {}
    last_id = None
    solver = core()
    from vggt_slam.submap import Submap

    paths = sorted((D / "vggt").glob("[0-9][0-9][0-9][0-9].npz"))
    if limit is not None:
        paths = paths[:limit]
    else:
        assert len(paths) == len(list((D / "rgb").glob("*.png"))[::8][:-9:4]) + 1
    all_ids = []
    n = 0
    selected = [paths[0]]
    for previous, path in itertools.pairwise(paths):
        if int(path.stem) > int(selected[-1].stem) + 8:
            selected.append(previous)
    if paths[-1] != selected[-1]:
        selected.append(paths[-1])
    for path in selected:
        with np.load(path) as a:
            ids = a["ids"]
            start = 0 if not n else int(np.searchsorted(ids, all_ids[-1][-1]))
            if n:
                assert ids[start] == all_ids[-1][-1]
            sub = Submap(n)
            keep = slice(start, None)
            sub.set_last_non_loop_frame_index(len(ids) - start - 1)
            solver.current_working_submap = sub
            k = a["intrinsics"][keep].astype("f")
            z = a["z"][keep].astype("f")
            pred = {
                "images": np.zeros((len(z), 3, *z.shape[1:]), dtype="f"),
                "extrinsic": np.linalg.inv(
                    a["T"][keep]
                    if start == 0
                    else np.linalg.inv(a["T"][start]) @ a["T"][keep]
                )[:, :3].astype("f"),
                "intrinsic": k,
                "depth": z[..., None],
                "depth_conf": a["conf"][keep].astype("f"),
                "detected_loops": [],
            }
            extra = attach(solver, pred, n, seen, ids[keep]) if loops else 0
            solver.add_points(pred)
            for i, frame in enumerate(ids[keep]):
                seen[frame] = (n, i)
            if len(all_ids) and not loops:
                last = solver.map.get_submap(last_id)
                last.pointclouds = last.colors = last.conf = last.conf_masks = None
            all_ids.append(ids[keep])
            last_id = n
            n += len(z) + extra
    solver.graph.optimize()
    poses = []
    for sub in solver.map.ordered_submaps_by_key():
        if sub.get_lc_status():
            continue
        poses.extend(sub.get_all_poses_world(solver.graph))
    ids, ix = np.unique(np.concatenate(all_ids), return_index=True)
    T = np.array(poses)[ix, :3]
    print("VGGT-SLAM", len(all_ids), len(ids), np.isfinite(T).all())
    if limit is None:
        out = D / ("sl4loops" if loops else "sl4")
        out.mkdir(exist_ok=True)
        np.savez(out / "sparse.npz", ids=ids, T=T, valid=np.ones(len(T), bool))


if __name__ == "__main__":
    run(loops="--loops" in sys.argv)
