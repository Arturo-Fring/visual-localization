"""Ускоренная съёмка RGB-Z из визуального glTF. Запуск из корня проекта."""

import json
from pathlib import Path

import cv2
import moderngl as gl
import numpy as np
from lab_dust2_assets import GLTF_TO_WORLD, accessor, load_export

RAW = Path("../assets/dust2/raw")
OUT = Path(".lab/dust2/anchor")
W, H = 480, 360
N, F = 0.05, 90.0


def calibration(w=W, h=H, fov=80 * np.pi / 180):
    f = w / 2 / np.tan(fov / 2)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])


def optical(yaw, pitch):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(pitch), np.sin(pitch)
    return np.array([[s, -c, 0], [-c * b, -s * b, -a], [a * c, a * s, -b]])


def geometry(m, b):
    # Один буфер POSITION может обслуживать сотни материалов. Берём только индексы грани.
    for node in m["nodes"]:
        if "mesh" not in node:
            continue
        t = np.array(node.get("matrix", np.eye(4)), np.float32).reshape(4, 4).T
        rot = (GLTF_TO_WORLD @ t[:3, :3]).astype("f")
        for p in m["meshes"][node["mesh"]]["primitives"]:
            a = p["attributes"]
            idx = accessor(m, b, p["indices"]).ravel()

            def get(k, a=a, idx=idx):
                return accessor(m, b, a[k])[idx]

            v = np.empty((len(idx), 7), "f")
            v[:, :3] = get("POSITION") @ rot.T + GLTF_TO_WORLD @ t[:3, 3]
            v[:, 3:5] = get("TEXCOORD_0")
            v[:, 5] = p["material"]
            v[:, 6] = 0.78 + 0.34 * np.maximum(
                0, (get("NORMAL") @ rot.T) @ np.array([0.32, -0.48, 0.81], "f")
            )
            yield v


class Raster:
    def __init__(self, w=W, h=H, k=None, *, source=None):
        self.w, self.h = w, h
        self.k = calibration(w, h) if k is None else k
        ctx = self.ctx = gl.create_standalone_context(backend="egl")
        print(ctx.info["GL_RENDERER"], flush=True)
        source = Path(source) if source is not None else RAW / "de_dust2.gltf"
        m, b, _ = load_export(source)
        colors = []
        textures = {}
        for mat in m["materials"]:
            # Полупрозрачные частицы пыли не должны давать непрозрачные грани и Z.
            p = mat["pbrMetallicRoughness"]
            ix = p.get("baseColorTexture", {}).get("index")
            layer = textures.setdefault(ix, len(textures))
            if mat["name"] == "dust_001b":
                layer = -1
            colors.append([*np.sqrt(p.get("baseColorFactor", [1] * 4)[:3]), layer])
        self.palette = ctx.texture(
            (len(colors), 1), 4, np.array(colors, "f"), dtype="f4"
        )
        size = 512
        self.tex = ctx.texture_array((size, size, len(textures)), 4)
        for ix, layer in textures.items():
            if ix is None:
                im = np.full((size, size, 4), 255, "uint8")
            else:
                uri = m["images"][m["textures"][ix]["source"]]["uri"]
                im = cv2.imread(str(source.parent / uri), cv2.IMREAD_UNCHANGED)
                im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
                im = cv2.cvtColor(
                    im,
                    cv2.COLOR_BGR2RGBA
                    if im.ndim == 2 or im.shape[2] == 3
                    else cv2.COLOR_BGRA2RGBA,
                )
                if im.dtype == np.uint16:
                    im = (im >> 8).astype("u1")
            self.tex.write(im, viewport=(0, 0, layer, size, size, 1))
        self.tex.build_mipmaps()
        self.tex.use(0)
        self.palette.use(1)
        n = sum(
            m["accessors"][p["indices"]]["count"]
            for node in m["nodes"]
            if "mesh" in node
            for p in m["meshes"][node["mesh"]]["primitives"]
        )
        buf = ctx.buffer(reserve=n * 28)
        start = 0
        for v in geometry(m, b):
            buf.write(v, offset=start)
            start += v.nbytes
        assert start == n * 28
        prog = self.prog = ctx.program(
            vertex_shader="""#version 330
        uniform mat4 projection;
        in vec3 pos; in vec2 uv; in float mat; in float light;
        out vec2 st; out float lum; flat out int id;
        void main(){gl_Position=projection*vec4(pos,1);st=uv;id=int(mat);lum=light;}
        """,
            fragment_shader="""#version 330
        uniform sampler2DArray diffuse; uniform sampler2D palette;
        in vec2 st; in float lum; flat in int id; out vec4 rgb;
        void main(){
            vec4 p=texelFetch(palette,ivec2(id,0),0);
            if(p.a<0.) discard;
            vec4 t=texture(diffuse,vec3(st,p.a));
            if(t.a<0.45) discard;
            rgb=vec4(lum*t.rgb*p.rgb,1);
        }""",
        )
        prog["palette"] = 1
        self.vao = ctx.vertex_array(
            prog, [(buf, "3f 2f 1f 1f", "pos", "uv", "mat", "light")]
        )
        self.fb = ctx.simple_framebuffer((w, h))
        self.fb.use()
        ctx.enable(gl.DEPTH_TEST)

    def capture(self, center, r, depth=True):
        # Нижняя строка OpenGL хранится первой, поэтому ось Y оптической камеры уже совпадает.
        w, h = self.w, self.h
        f = self.k[0, 0]
        proj = np.array(
            [
                [2 * f / w, 0, 0, 0],
                [0, 2 * f / h, 0, 0],
                [0, 0, (F + N) / (F - N), -2 * N * F / (F - N)],
                [0, 0, 1, 0],
            ]
        )
        view = np.eye(4)
        view[:3, :3] = r
        view[:3, 3] = -r @ center
        self.prog["projection"].write((proj @ view).T.copy().astype("f"))
        self.fb.clear(0.63, 0.78, 0.93)
        self.vao.render()
        rgb = np.frombuffer(self.fb.read(components=3), np.uint8).reshape(h, w, 3)
        if not depth:
            return rgb, None
        z = np.frombuffer(
            self.fb.read(attachment=-1, components=1, dtype="f4"), "f"
        ).reshape(h, w)
        return rgb, N * F / (F - z * (F - N))


if __name__ == "__main__":
    source = OUT.parent / "global-survey"
    cam = Raster(320, 240, calibration(320, 240, 1.22))
    errors = []
    for i in range(0, 224, 7):
        role = "reference" if i < 112 else "query"
        name = f"{role}_{i % 112:03}"
        pose = json.loads((source / f"simulation/evaluation/{name}.json").read_text())
        T = np.array(pose["T_world_optical"])
        rgb, z = cam.capture(T[:3, 3], T[:3, :3].T)
        d = source / "sensor" / role / name
        gt = np.load(d / "depth_m.npy")
        delta = np.abs(gt - z)[np.isfinite(gt) & (gt > 0) & (gt < 15)]
        errors.append([np.median(delta), np.mean(delta < 0.05)])
        if i == 0:
            cv2.imwrite(
                str(OUT / "compare.jpg"),
                np.hstack([cv2.imread(str(d / "rgb.png")), rgb[:, :, ::-1]]),
            )
    print(np.percentile(errors, [0, 50, 100], axis=0))
    np.savetxt(OUT / "depth_check.csv", errors, delimiter=",")
