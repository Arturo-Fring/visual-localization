"""Рендерер четырёхугольников Replica с атласами PTex в пределах памяти GPU."""

import moderngl as gl
import numpy as np
from raster import Raster, calibration


class Batches:
    def __init__(self, uniform):
        self.items = []
        self.uniform = uniform

    def render(self):
        for tex, vao in self.items:
            tex.use(0)
            self.uniform.value = tex.width
            vao.render()


class Apartment(Raster):
    def __init__(self, path):
        self.w, self.h = 480, 360
        self.k = calibration()
        ctx = self.ctx = gl.create_standalone_context(backend="egl")
        print(ctx.info["GL_RENDERER"], flush=True)
        a = np.load(path / "mesh.npz")
        v, q = a["v"], a["q"]
        size = int(a["tile"])
        # На границах тайлов ограничиваем билинейную выборку своим четырёхугольником.
        self.prog = ctx.program(
            vertex_shader="""#version 330
        uniform mat4 projection;
        uniform int width;
        uniform int tile;
        in vec3 pos;
        out vec2 uv;
        flat out vec2 origin;
        void main(){
            gl_Position=projection*vec4(pos,1);
            int i=gl_VertexID/6;
            int n=width/tile;
            origin=vec2(i%n,i/n)*float(tile);
            int k=gl_VertexID%6;
            uv=vec2((k==1||k==2||k==4)?1.:0.,(k==2||k==4||k==5)?1.:0.);
        }""",
            fragment_shader="""#version 330
        uniform int tile;
        uniform int width;
        uniform sampler2D hdr;
        in vec2 uv;
        flat in vec2 origin;
        out vec4 rgb;
        void main(){
            vec3 c=texture(hdr,(origin+clamp(uv*tile,vec2(.5),vec2(tile-.5)))/width).rgb;
            c=pow(c,vec3(1.6969))*4.;
            float p=sqrt(dot(c*c,vec3(.299,.587,.114)));
            rgb=vec4(pow(max(vec3(0.),mix(vec3(p),c,1.5)),vec3(1./1.6969)),1.);
        }""",
        )
        self.prog["tile"] = size
        self.vao = Batches(self.prog["width"])
        start = 0
        # LUT для хранения HDR на GPU. Коэффициенты отображения взяты из ReplicaSDK.
        with np.errstate(invalid="ignore"):
            linear = np.arange(65536, dtype="u2").view("f2").astype("f")
            lut = np.rint(
                np.nan_to_num(np.clip(linear * 0.025 / 4, 0, 1)) ** (1 / 1.6969) * 255
            ).astype("u1")
        for i, (count, width) in enumerate(zip(a["counts"], a["width"], strict=True)):
            width = int(width)
            mesh = v[q[start : start + count][:, [0, 1, 2, 0, 2, 3]]].astype("f")
            start += count
            vao = ctx.vertex_array(self.prog, [(ctx.buffer(mesh), "3f", "pos")])
            file = path / "textures" / f"{i}-color-ptex.hdr"
            cache = file.with_suffix(".rgb8")
            if not cache.exists() or cache.stat().st_size != width * width * 3:
                raw = np.memmap(file, "u2", "r", shape=(width, width, 3))
                with cache.open("wb") as f:
                    for part in np.array_split(raw, 32):
                        lut[part].tofile(f)
            tex = ctx.texture((width, width), 3, np.memmap(cache, "u1", "r"))
            self.vao.items.append((tex, vao))
        self.fb = ctx.simple_framebuffer((self.w, self.h))
        self.fb.use()
        ctx.enable(gl.DEPTH_TEST)
