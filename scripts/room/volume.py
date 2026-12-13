"""Разреженный TSDF. Цвет, метрическая глубина и все внешние параметры из одной сборки."""

import sys
import time

import numpy as np
import open3d as o
from PIL import Image
from room_data import bundle, depth, grid_k, survey


def fuse(mode, site):
    p = bundle(mode, site)
    f = dict(np.load(p / "frame.npz"))
    rgb = survey(mode, site) / "rgb"
    t = time.monotonic()
    vox = 0.05
    api = o.pipelines.integration
    vol = api.ScalableTSDFVolume(vox, 3 * vox, api.TSDFVolumeColorType.RGB8)
    for i, c, r in zip(f["ids"], f["xyz"], f["rot"], strict=True):
        z = depth(mode, site, i).astype("f")
        h, w = z.shape
        k = grid_k(f["K"], w)
        pin = o.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        with Image.open(rgb / f"{i:05}.png") as im:
            col = np.array(im.convert("RGB").resize((w, h)))
        view = o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(col),
            o.geometry.Image(z),
            depth_scale=1.0,
            depth_trunc=7.0,
            convert_rgb_to_intensity=False,
        )
        mat = np.eye(4)
        mat[:3, :3] = r.T
        mat[:3, 3] = -r.T @ c
        vol.integrate(view, pin, mat)
    mesh = vol.extract_triangle_mesh()
    del vol
    # Удаляем только изолированные треугольники, не зашиваем пустые участки.
    label, count, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(count)[np.asarray(label)] < 3)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices).astype("f")
    tri = np.asarray(mesh.triangles).astype("i4")
    col = np.rint(np.asarray(mesh.vertex_colors) * 255).astype("u1")
    np.savez(
        p / "surface.npz",
        v=v,
        tri=tri,
        color=col,
        normal=np.asarray(mesh.vertex_normals).astype("f"),
        voxel=vox,
        area=mesh.get_surface_area(),
    )
    print(
        mode,
        site,
        len(v),
        len(tri),
        round(mesh.get_surface_area(), 1),
        round(time.monotonic() - t, 2),
        flush=True,
    )


if __name__ == "__main__":
    fuse(*sys.argv[1:])
