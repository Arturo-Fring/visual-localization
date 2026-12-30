"""Экспорт измеренной поверхности, без дорисовки скрытых частей."""

import open3d as o
from base import D, E, Path, load, np, out, project, read, transform
from metrics import cloud
from scipy.spatial import cKDTree

sys_path = Path(".lab/envs/da3-small-cpu/lib/python3.12/site-packages")
import sys

sys.path.append(str(sys_path))
import trimesh


def main(site):
    p = out / (site + "_masked")
    keys = read(p / "keys.json")
    sel = dict(np.load(p / "selected.npz"))
    P = sel["P"]
    ids = sel["ids"]
    mesh = o.io.read_triangle_mesh(str(p / "surface.ply"))
    if site == "body":
        v = np.asarray(mesh.vertices)
        # Ограничиваем область торса, исключаем стену и отдельные предметы за спиной.
        mesh.remove_vertices_by_mask(
            (v[:, 1] > 0.93) | (v[:, 1] < 0.335) | (v[:, 0] < -0.505) | (v[:, 0] > 0.38)
        )
    labels, count, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.array(labels) != np.argmax(count))
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    norm = np.asarray(mesh.vertex_normals)
    color = np.zeros_like(v)
    w = np.zeros(len(v))
    tree = cKDTree(v)
    samples, colors = [], []
    for j, t in zip(ids, P):
        with load(*keys[j]) as f:
            im = f["rgb_original"]
            z = f["depth"] * 0.001
        # Цветное облако из отдельных лучей D4. Сетка служит только маской.
        rays = cloud(z, 8)
        world = transform(t @ E, rays)
        xx, yy = np.rint(project(transform(E, rays))).astype(int).T
        close = tree.query(
            world, distance_upper_bound=0.006 if site == "head" else 0.012
        )[0]
        take = np.isfinite(close) & (xx >= 0) & (xx < 640) & (yy >= 0) & (yy < 480)
        samples.append(world[take])
        colors.append(im[yy[take], xx[take]])
        a = transform(np.linalg.inv(t @ E), v)
        b = transform(np.linalg.inv(t), v)
        valid = np.flatnonzero(a[:, 2] > 0.16)
        u, y = np.rint(project(a[valid], D)).astype(int).T
        x, h = np.rint(project(b[valid])).astype(int).T
        k = (
            (x >= 0)
            & (x < 640)
            & (h >= 0)
            & (h < 480)
            & (u >= 0)
            & (u < 640)
            & (y >= 0)
            & (y < 480)
        )
        l = valid[k]
        err = abs(z[y[k], u[k]] - a[l, 2])
        sigma = 0.005 if site == "head" else 0.012
        weight = (
            np.exp(-0.5 * (err / sigma) ** 2)
            * np.clip(norm[l] @ (-t[:3, 2]), 0, 1) ** 2
        )
        color[l] += weight[:, None] * im[h[k], x[k]]
        w[l] += weight
    ok = w > 0.02
    color[ok] /= w[ok, None]
    color[~ok] = 146
    print(
        site,
        "vertices / triangles / painted / bounds",
        len(v),
        len(mesh.triangles),
        ok.mean(),
        np.ptp(v, axis=0),
    )
    mesh.vertex_colors = o.utility.Vector3dVector(color.clip(0, 255) / 255)
    center = np.r_[np.median(v[:, :2], axis=0), v[:, 2].min()]
    v -= center
    o.io.write_triangle_mesh(str(p / (site + ".ply")), mesh)
    pc = o.geometry.PointCloud(o.utility.Vector3dVector(np.vstack(samples) - center))
    pc.colors = o.utility.Vector3dVector(np.vstack(colors) / 255)
    pc = pc.voxel_down_sample(0.0015 if site == "head" else 0.003)
    print(site, "D4 points", len(pc.points))
    o.io.write_point_cloud(str(p / (site + "_points.ply")), pc)
    # В glTF вертикаль Y, цвета вершин линейные.
    gl = trimesh.Trimesh(
        v.copy(),
        np.asarray(mesh.triangles),
        vertex_colors=np.rint((color.clip(0, 255) / 255) ** 2.2 * 255).astype("u1"),
        process=False,
    )
    gl.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    gl.export(p / (site + ".glb"))
    test = trimesh.load(p / (site + ".glb"), force="mesh", process=False)
    assert len(test.faces) == len(mesh.triangles) and test.visual.kind == "vertex"
    np.save(p / "painted.npy", ok)


for site in ("head", "body"):
    main(site)
