"""TSDF по D4. Поза RGB переводится в позу глубиномера ровно один раз."""

import sys

import open3d as o
from base import D, E, csv, cv, lift, load, np, out, project, read, transform
from metrics import cloud

o.utility.random.seed(42)


def frame(n, i, person=False):
    with load(n, i) as f:
        d = f["depth"].astype("f") * 0.001
        rgb = f["rgb_original"]
    d[(d < 0.16) | (d > 4)] = 0
    if person:
        h = "head" in n
        d[d > (0.54 if h else 0.88)] = 0
        if not h:
            d[:, :110] = 0
            if i >= 300:
                d[:, :172] = 0
        d = cv.medianBlur(d, 3)
        m = (d > 0).astype("u1")
        _nc, L, stats, _c = cv.connectedComponentsWithStats(
            cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((9, 9), "u1"))
        )
        d[stats[L, cv.CC_STAT_AREA] < 3500] = 0
        edge = cv.dilate(d, None) - cv.erode(d, None)
        d[edge > 0.035] = 0
    y, x = np.nonzero(d)
    z = d[y, x]
    uv = project(transform(E, lift(np.stack([x, y], 1), z))).astype("f")
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < 639) & (uv[:, 1] >= 0) & (uv[:, 1] < 479)
    # Вне цветного поля нет наблюдаемого цвета. Показываем нейтральную поверхность.
    color = np.full_like(rgb, 146)
    u, v = np.rint(uv[ok]).astype(int).T
    color[y[ok], x[ok]] = rgb[v, u]
    return d, color


def up_basis(P):
    up = -np.median(P[:, :3, 1], 0)
    up /= np.linalg.norm(up)
    return basis(up, 0)


def basis(up, h):
    x = np.eye(3)[np.argmin(abs(up))]
    x = x - up * (up @ x)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(up, x), up])
    T[2, 3] = -h
    return T


def floor(keys, P):
    coarse = up_basis(P)
    pts = []
    for (n, i), t in zip(keys[::4], P[::4]):
        with load(n, i) as f:
            d = f["depth"] * 0.001
        pts.append(transform(coarse @ t @ E, cloud(d, 12)))
    pts = np.vstack(pts)
    z = np.median((coarse @ P)[:, 2, 3])
    pc = o.geometry.PointCloud(o.utility.Vector3dVector(pts[pts[:, 2] < z - 0.4]))
    planes = []
    for j in range(10):
        if len(pc.points) < 500:
            break
        a, idx = pc.segment_plane(0.035, 3, 600)
        pc = pc.select_by_index(idx, invert=True)
        if abs(a[2]) > 0.88:
            if a[2] < 0:
                a = -a
            planes.append((len(idx), a, z + a[3]))
    print("floor candidates", planes)
    _, a, _ = max((t for t in planes if t[2] > 0.55), key=lambda t: t[0])
    return basis(a[:3], -a[3]) @ coarse


def fuse(p, keys, P, vox, person=False, tag="surface", filter_depth=None):
    api = o.pipelines.integration
    vol = api.ScalableTSDFVolume(vox, 3 * vox, api.TSDFVolumeColorType.RGB8)
    pin = o.camera.PinholeCameraIntrinsic(640, 480, D[0, 0], D[1, 1], D[0, 2], D[1, 2])
    for key, t in zip(keys, P):
        d, rgb = frame(*key, person)
        if filter_depth is not None:
            d = filter_depth(key, d)
        view = o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(rgb),
            o.geometry.Image(d),
            depth_scale=1.0,
            depth_trunc=4.0,
            convert_rgb_to_intensity=False,
        )
        vol.integrate(view, pin, np.linalg.inv(t @ E))
    mesh = vol.extract_triangle_mesh()
    if not person and tag == "surface":
        voxels = vol.extract_voxel_point_cloud()
        np.savez(
            p / "tsdf.npz",
            xyz=np.asarray(voxels.points, dtype="f")[::5],
            value=np.asarray(voxels.colors, dtype="f")[::5, 0] * 2 - 1,
        )
    del vol
    lab, num, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(
        np.array(num)[np.array(lab)] < (max(num) * 0.02 if person else 30)
    )
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(
        p,
        tag,
        len(keys),
        len(mesh.vertices),
        len(mesh.triangles),
        mesh.get_axis_aligned_bounding_box().get_extent(),
    )
    o.io.write_triangle_mesh(str(p / (tag + ".ply")), mesh)
    if person:
        pc = o.geometry.PointCloud(mesh.vertices)
        pc.colors = mesh.vertex_colors
        o.io.write_point_cloud(str(p / (tag + "_points.ply")), pc)
    return mesh


def hybrid(site, j):
    p = out / site
    f = dict(np.load(p / f"pix{j}.npz"))
    T = f["T"].astype(float)
    n = str(f["name"])
    s = next(
        float(r["scale"])
        for r in csv.DictReader((p / "pix.csv").open())
        if r["window"] == f"pix{j}" and r["method"] == "scaled"
    )
    T[:, :3, 3] *= s
    person = site in ("head", "body")
    P = up_basis(T) @ T
    fuse(p, [(n, i) for i in f["ids"]], P, 0.003 if person else 0.025, person, "hybrid")


def room(site):
    p = out / site
    keys = read(p / "keys.json")
    g = dict(np.load(p / "graph.npz"))
    ids = np.flatnonzero(g["L"] == 0)
    P = g["X"][ids]
    B = floor([keys[k] for k in ids], P)
    X = B @ g["X"]
    np.save(p / "basis.npy", B)
    print(site, "camera heights", np.percentile(X[ids, 2, 3], [0, 10, 50, 90, 100]))
    fuse(p, [keys[k] for k in ids], X[ids], 0.03)
    hybrid(site, 0)


if __name__ == "__main__":
    for site in sys.argv[1:]:
        room(site)
