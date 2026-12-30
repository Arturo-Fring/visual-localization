"""Сводка геометрии, опоры и отказов на общей шкале кадров."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from base import np, read
from diagnose_v2 import rows
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from windows import root, sites


def plot(site, n):
    p = root / site
    f = dict(np.load(p / "observed.npz"))
    g = dict(np.load(p / "aug.npz"))
    P = np.load(p / "basis.npy") @ g["X"]
    c = P[g["L"] == 0, :2, 3]
    o = f["origin"] - 0.025
    end = o + 0.05 * np.array(f["state"].shape)
    ext = (o[0], end[0], o[1], end[1])
    fig = plt.figure(figsize=(14, 8), layout="constrained", facecolor="#fafbfd")
    grid = fig.add_gridspec(2, 3, height_ratios=[3, 1])
    colors = ["#e6e9ee", "#159989", "#374353"]
    palette = ListedColormap(colors)
    for k, (title, v) in enumerate(
        [
            ("Наблюдаемость", f["state"]),
            ("Сетка STUDIO base", np.where(f["auto_reason"] == 0, 1, 0)),
            ("Области наблюдения", f["regions"]),
        ]
    ):
        ax = fig.add_subplot(grid[0, k])
        ax.set_facecolor(colors[0])
        if k == 2:
            ax.imshow(
                np.ma.masked_less(v.T, 0),
                origin="lower",
                extent=ext,
                interpolation="nearest",
                cmap="tab20",
            )
        else:
            ax.imshow(
                v.T,
                origin="lower",
                extent=ext,
                interpolation="nearest",
                cmap=palette,
                vmin=0,
                vmax=2,
            )
        if k == 0:
            ax.legend(
                handles=[
                    Patch(color=color, label=label)
                    for color, label in zip(
                        colors, ["Неизвестно", "Свободно по лучам", "Препятствие"]
                    )
                ],
                loc="lower left",
                fontsize=8,
                ncol=1,
            )
        elif k == 1:
            ax.scatter(*c.T, s=1, c="#41475e", alpha=0.4)
            ax.text(
                0.5,
                0.025,
                "Полный габарит с известной опорой  •  0 м²"
                if f["labels"].max() < 0
                else "Проверить габарит",
                ha="center",
                transform=ax.transAxes,
                fontsize=9,
            )
        else:
            for row in read(root / "blend.json"):
                a = row["answer"]
                if row["seq"] == n and a and a["map"] == site:
                    ax.scatter(*a["xyz"][:2], s=4, color="#161e30", linewidths=0)
            ax.text(
                0.5,
                0.025,
                "Точки  •  ответы RGB-D",
                ha="center",
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.set(
            xlim=(c[:, 0].min() - 2, c[:, 0].max() + 2),
            ylim=(c[:, 1].min() - 2.5, c[:, 1].max() + 2),
            xlabel="X, м",
            ylabel="Y, м",
        )
        ax.set_title(title, loc="left", fontweight="bold", color="#233248")
        ax.spines[:].set_visible(False)
    ax = fig.add_subplot(grid[1, :])
    ax.set_facecolor("#e6e9ee")
    names = ["s_all_full", "x_all_full", "rp_all_full", "rgb", "rgbd", "blend"]
    sw = ["#dce2e9", "#00786d", "#efae47", "#a54539", "#60449b", "#171c29"]
    values = []
    for name in names:
        line = []
        for r in rows(root / f"{name}.csv"):
            if r["seq"] != n:
                continue
            line.append(
                0
                if not r["room"]
                else 5
                if r["room"] != site
                else 4
                if int(r["N"]) < 500
                else 1
                if float(r["med"]) < 0.05
                else 2
                if float(r["med"]) <= 0.15
                else 3
            )
        values.append(line)
    ax.imshow(
        values,
        cmap=ListedColormap(sw),
        vmin=0,
        vmax=5,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_yticks(
        range(len(names)),
        [
            "RootSIFT",
            "XFeat",
            "Смешанный поиск",
            "Фильтр RGB",
            "RGB-D · 3",
            "RGB-D · 3 + 9",
        ],
    )
    ax.set_xlabel(f"{n}   /   кадр development")
    ax.spines[:].set_visible(False)
    ax.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(
                sw,
                [
                    "Отказ",
                    "ΔZ < 5 см",
                    "5–15 см",
                    "> 15 см",
                    "Нет оценки",
                    "Чужая комната",
                ],
            )
        ],
        ncol=6,
        loc="lower right",
        bbox_to_anchor=(1, 1),
        frameon=False,
    )
    fig.suptitle(
        f"Помещение {site[-1]}     /     D435     •     Согласованность поверхностей и покрытие",
        fontsize=17,
        fontweight="bold",
        color="#233248",
    )
    fig.savefig(p / "overview.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    for s, n in zip(sites, ["query_01", "stereo_query"]):
        plot(s, n)
