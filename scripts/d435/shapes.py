import matplotlib.pyplot as plt
import open3d as o
from base import np, out

for site in ["head_masked", "body_masked"]:
    p = out / site
    mesh = o.io.read_triangle_mesh(str(p / "surface.ply"))
    x = np.asarray(mesh.vertices)
    sel = dict(np.load(p / "selected.npz"))
    P = sel["P"]
    lab, num, _ = mesh.cluster_connected_triangles()
    print(site, sorted(num, reverse=True)[:12])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for j, (u, v) in enumerate([(0, 2), (1, 2), (0, 1)]):
        ax = axes[j]
        ax.scatter(x[:, u], x[:, v], s=0.005, alpha=0.3)
        if j == 2:
            ax.scatter(P[:, 0, 3], P[:, 1, 3], c=np.arange(len(P)), s=4)
            for k in range(0, len(P), 20):
                ax.text(P[k, 0, 3], P[k, 1, 3], str(k), fontsize=8)
        ax.axis("equal")
    fig.savefig(p / "shape.png", dpi=100)
