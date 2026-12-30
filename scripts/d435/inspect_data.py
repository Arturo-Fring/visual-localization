from base import cv, np, out, read

for a in read(out / "inventory.json"):
    if a["good"]:
        print(
            a["name"],
            a["good"],
            round(a["seconds"], 2),
            a["depth"]["drops"],
            a["rgb_original"]["drops"],
            a["depth"]["duplicates"],
            a["rgb_original"]["duplicates"],
            round(a["abs_skew95"], 2),
            round(a["rgb_original"]["max_skew"], 2),
            a["lap"][1],
            a["adj_weak"],
            a["far20"],
            a["emitter"],
        )
        im = cv.imread(str(out / a["name"] / "sheet.jpg"))
        cv.imwrite(
            str(out / (a["name"] + ".jpg")),
            cv.resize(
                np.vstack([im[j : j + 150] for j in range(0, 1200, 300)]), (800, 480)
            ),
        )
