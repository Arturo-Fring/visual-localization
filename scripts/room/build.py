"""Переиспользование измерений и оптимизатора Transfer в независимых каталогах."""

import os
import sys

from room_data import ROOT, inputs


def run(mode, site, action):
    p = (
        ROOT / mode / "atlas" / site
        if mode.endswith(("_planes", "_seed", "_order", "_regular"))
        else inputs(mode, site)
    )
    os.environ["MOTION_ROOT"] = str(p)
    import workspace

    workspace.ROOT = ROOT / mode
    if action == "pairs":
        import depth_graph

        depth_graph.cv2.setNumThreads(1)
        depth_graph.run(site)
    elif action == "verify":
        import verify_edges

        verify_edges.run(site)
    elif action == "sync":
        import sync

        sync.solve(site, False)
    elif action == "fuse":
        import fuse

        fuse.make(site)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    run(*sys.argv[1:])
