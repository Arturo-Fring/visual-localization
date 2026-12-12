"""Декодирование записи. Проверяем цвета вероятностей, выбор и динамику независимо от GUI."""

import json

import numpy as np
from field_data import N_DIR, RINGS, THIRD, P
from rerun.experimental import RrdReader


def check():
    tab = np.load(P / "features.npz")
    q = np.load(P / "eval/probes.npz")
    e = np.load(P / "eval/errors.npz")
    expected = np.load(P / ("forecast3.npz" if THIRD else "forecast2.npz"))[
        "full_trees"
    ]
    n = int(tab["grid"])
    poses = {}
    fields = {}
    counts = {}
    fixed = {}
    reader = RrdReader(str(P / "localizability.rrd"))
    for c in reader.store().stream():
        key = str(c.entity_path)
        b = c.to_record_batch()
        counts[key] = counts.get(key, 0) + b.num_rows
        if key in ("/map/field", "/map/truth"):
            time = b.column("кадр").to_pylist()
            if key == "/map/truth":
                poses.update(
                    zip(time, b.column("Arrows3D:origins").to_pylist(), strict=True)
                )
            else:
                fields.update(
                    zip(time, b.column("Points3D:colors").to_pylist(), strict=True)
                )
                for arr in b.column("Points3D:positions").to_pylist():
                    np.testing.assert_allclose(
                        np.array(arr)[:, :2], tab["centers"][:n, :2], atol=2e-6
                    )
        elif key in ("/map/new/rays", "/map/rotate/rays"):
            fixed[key] = [
                np.array(b.column("Arrows3D:" + k).to_pylist()[0])[:, :2]
                for k in ("origins", "vectors")
            ]
        elif key.startswith("/map/gains_"):
            fixed[key] = np.array(b.column("Points3D:positions").to_pylist()[0])[:, :2]
    assert len(fields) == 32
    # Формат Rerun 0xRRGGBBAA.
    for j in range(32):
        col = np.array(fields[j * 1200 // 32], dtype="uint32")
        c = np.stack([(col >> shift) & 255 for shift in (24, 16, 8)], axis=1)
        for k, ramp in enumerate(((205, 247, 0), (49, 183, 140), (66, 66, 126))):
            np.testing.assert_allclose(
                c[:, k], np.interp(expected[:n, j], [0, 0.5, 1], ramp), atol=1
            )
    assert counts["/best"] == counts["/worst"] == RINGS
    assert len(poses) == counts["/stream"] == counts["/map/track"] == counts["/map/raw"]
    assert 375 in poses and 1125 in poses
    ticks = np.array(sorted(poses))
    actual = np.array([poses[t][0][:2] for t in ticks])
    np.testing.assert_allclose(actual, q["xy"][ticks + RINGS * N_DIR], atol=2e-6)
    movement = np.linalg.norm(np.diff(actual, axis=0), axis=1)
    jump = ticks[1:] % 150 == 75
    result = {
        "fields": len(fields),
        "grid": n,
        "samples": len(poses),
        "jumps_m": (movement[jump] * q["scale"]).tolist(),
    }
    for key, method in [
        ("rotate", "rotate"),
        ("move", "rim_move" if THIRD else "risk"),
    ]:
        act = np.load(P / "actions.npz")[method]
        origins, vectors = fixed[
            "/map/" + ("new" if key == "move" else "rotate") + "/rays"
        ]
        np.testing.assert_allclose(
            origins, tab["centers"][act[:, 0], :2].repeat(2, axis=0), atol=2e-6
        )
        yaw = tab["angles"][act[:, 1:]].ravel()
        np.testing.assert_allclose(
            vectors / np.linalg.norm(vectors, axis=1)[:, None],
            np.c_[np.cos(yaw), np.sin(yaw)],
            atol=1e-6,
        )
        d = e[f"pnp_{method}_1"]
        for name, sel in [
            ("recovered", d <= 0.25),
            ("gross", d > 2),
            ("unchanged", np.isnan(d)),
        ]:
            data = fixed.get("/map/gains_" + key + "/" + name, np.empty((0, 2)))
            np.testing.assert_allclose(
                data, q["xy"][sel & np.isnan(e["pnp"])], atol=2e-6
            )
            result[key + "_" + name] = len(data)
    print(P, result)
    (P / "eval/recording.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    check()
