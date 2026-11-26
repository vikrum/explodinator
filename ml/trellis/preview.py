"""
Offscreen textured preview of a GLB (moderngl, 4 views in a 2x2 grid) + mesh stats.

    .venv/bin/python preview.py outputs/foo.glb [--out outputs/foo_preview.png]
"""
import argparse
import json

import moderngl
import numpy as np
import trimesh
from PIL import Image

VS = """
#version 330
uniform mat4 mvp; uniform mat3 nmat;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 v_n; out vec2 v_uv;
void main(){ gl_Position = mvp*vec4(in_pos,1.0); v_n = nmat*in_nrm; v_uv = in_uv; }
"""
FS = """
#version 330
uniform sampler2D tex; uniform int has_tex;
in vec3 v_n; in vec2 v_uv; out vec4 f;
void main(){
  vec3 base = has_tex==1 ? texture(tex, v_uv).rgb : vec3(0.75);
  vec3 n = normalize(v_n); if(!gl_FrontFacing) n = -n;
  float l = 0.35 + 0.65*max(dot(n, normalize(vec3(0.4,0.8,0.6))),0.0);
  f = vec4(base*l, 1.0);
}
"""


def look_at(eye, target, up):
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4); m[0, :3] = s; m[1, :3] = u; m[2, :3] = -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def persp(fovy, aspect, n, f):
    t = 1 / np.tan(np.radians(fovy) / 2)
    m = np.zeros((4, 4)); m[0, 0] = t / aspect; m[1, 1] = t
    m[2, 2] = (f + n) / (n - f); m[2, 3] = 2 * f * n / (n - f); m[3, 2] = -1
    return m


def stats(mesh: trimesh.Trimesh):
    has_tex = bool(getattr(mesh.visual, "uv", None) is not None)
    # geometry-only copy, welded by position (UV seams otherwise split everything)
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True, merge_tex=True, merge_norm=True)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    comps = mesh.split(only_watertight=False)
    sizes = sorted((len(c.faces) for c in comps), reverse=True)
    edges = mesh.edges_sorted
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "faces": int(len(mesh.faces)), "vertices": int(len(mesh.vertices)),
        "components": len(comps), "largest_components": sizes[:8],
        "boundary_edges": int((counts == 1).sum()),
        "extents": [round(float(x), 3) for x in mesh.extents],
        "has_texture": has_tex,
    }


def render(mesh: trimesh.Trimesh, size=512):
    ctx = moderngl.create_standalone_context()
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    v = mesh.vertices.astype("f4")
    c = (v.max(0) + v.min(0)) / 2; r = np.linalg.norm(v.max(0) - v.min(0)) / 2
    v = (v - c) / r
    nrm = mesh.vertex_normals.astype("f4")
    uv = getattr(mesh.visual, "uv", None)
    has_tex = uv is not None
    uv = uv.astype("f4") if has_tex else np.zeros((len(v), 2), "f4")
    data = np.hstack([v, nrm, uv]).astype("f4")
    vbo = ctx.buffer(data.tobytes()); ibo = ctx.buffer(mesh.faces.astype("i4").tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")], ibo)
    if has_tex:
        img = mesh.visual.material.baseColorTexture
        img = img.convert("RGB")  # glTF uv origin top-left; trimesh already flipped v
        tex = ctx.texture(img.size, 3, img.transpose(Image.FLIP_TOP_BOTTOM).tobytes())
        tex.use(0); prog["tex"].value = 0
    prog["has_tex"].value = int(has_tex)
    fbo = ctx.simple_framebuffer((size, size)); fbo.use()
    ctx.enable(moderngl.DEPTH_TEST)
    tiles = []
    P = persp(35, 1, 0.1, 10)
    for az, el in [(30, 20), (120, 20), (210, 20), (0, 70)]:
        a, e = np.radians(az), np.radians(el)
        eye = 3.2 * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
        V = look_at(eye, np.zeros(3), np.array([0, 1, 0.0]))
        mvp = (P @ V).astype("f4")
        prog["mvp"].write(mvp.T.tobytes()); prog["nmat"].write(np.eye(3, dtype="f4").tobytes())
        fbo.clear(1, 1, 1, 1)
        vao.render()
        tiles.append(Image.frombytes("RGB", (size, size), fbo.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM))
    grid = Image.new("RGB", (size * 2, size * 2))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % 2) * size, (i // 2) * size))
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb"); ap.add_argument("--out")
    a = ap.parse_args()
    scene = trimesh.load(a.glb)
    mesh = scene.to_geometry() if isinstance(scene, trimesh.Scene) else scene
    print(json.dumps(stats(mesh)))
    out = a.out or a.glb.rsplit(".", 1)[0] + "_preview.png"
    render(mesh).save(out)
    print(out)


if __name__ == "__main__":
    main()
