"""Облегчённая геометрия только для интерактивного просмотра больших записей."""

import sys

import numpy as np
import open3d as o
from room_data import bundle


def run(mode, site):
    p = bundle(mode, site)
    out = p / "preview"
    out.mkdir(exist_ok=True)
    data = np.load(p / "surface.npz")
    mesh = o.geometry.TriangleMesh(
        o.utility.Vector3dVector(data["v"]), o.utility.Vector3iVector(data["tri"])
    )
    mesh.vertex_colors = o.utility.Vector3dVector(data["color"] / 255.0)
    small = mesh.simplify_vertex_clustering(0.12 if site == "office" else 0.09)
    del mesh
    small.compute_vertex_normals()
    np.savez(
        out / "surface.npz",
        v=np.asarray(small.vertices).astype("f"),
        tri=np.asarray(small.triangles).astype("i4"),
        normal=np.asarray(small.vertex_normals).astype("f"),
        color=np.rint(np.asarray(small.vertex_colors) * 255).astype("u1"),
    )
    print(mode, site, len(small.triangles), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
