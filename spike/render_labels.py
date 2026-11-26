"""Render coloured part previews from 4 views (2x2 grid PNG).

Run with the ml/parts env:
  ml/parts/.venv/bin/python spike/render_labels.py MESH.glb LABELS.npy --out out.png
  ml/parts/.venv/bin/python spike/render_labels.py PARTS.glb --out out.png [--explode 0.4]

With LABELS.npy: faces of trimesh.load(MESH, force='mesh') are coloured by label.
Without labels: MESH is a postprocess parts GLB; faces are coloured by their part_XX
node (caps drawn darker), optionally exploded radially by --explode * object radius.
--textured renders the GLB's own albedo instead of label colours.
"""

import argparse
import colorsys
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml", "parts"))
import raster  # noqa: E402
import trimesh  # noqa: E402


def palette(n, seed=3):
    rng = np.random.default_rng(seed)
    hues = (np.arange(n) * 0.618034 + rng.random()) % 1.0
    cols = [colorsys.hsv_to_rgb(h, 0.65 if i % 2 else 0.85, 0.95 if i % 3 else 0.8) for i, h in enumerate(hues)]
    return np.asarray(cols, np.float32)


def load_parts_glb(path, explode):
    scene = trimesh.load_scene(path)
    Vs, Fs, lab, cap, off = [], [], [], [], 0
    names = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        if not isinstance(g, trimesh.Trimesh):
            continue
        m = re.match(r"(part_\d+)", node)
        pid = names.setdefault(m.group(1) if m else node, len(names))
        v = trimesh.transform_points(g.vertices, T)
        Vs.append(v); Fs.append(g.faces + off); off += len(v)
        lab.append(np.full(len(g.faces), pid)); cap.append(np.full(len(g.faces), node.endswith("_cap")))
    V = np.vstack(Vs); F = np.vstack(Fs); lab = np.concatenate(lab); cap = np.concatenate(cap)
    if explode > 0:
        c = V.mean(0)
        r = np.linalg.norm(V - c, axis=1).max()
        for p in np.unique(lab):
            vid = np.unique(F[lab == p])
            pc = V[vid].mean(0)
            d = pc - c
            d = d / (np.linalg.norm(d) + 1e-9)
            V[vid] += d * explode * r
    return trimesh.Trimesh(V, F, process=False), lab, cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("labels", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--explode", type=float, default=0.0)
    ap.add_argument("--textured", action="store_true")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    cap = None
    if a.labels:
        mesh = trimesh.load(a.mesh, force="mesh")
        lab = np.load(a.labels).reshape(-1)
        assert len(lab) == len(mesh.faces), (len(lab), len(mesh.faces))
    else:
        mesh, lab, cap = load_parts_glb(a.mesh, a.explode)
    n = int(lab.max()) + 1 if len(lab) else 1
    pal = palette(max(n, 1))
    fc = np.where(lab[:, None] >= 0, pal[np.clip(lab, 0, None)], 0.2)
    if cap is not None:
        fc = np.where(cap[:, None], fc * 0.45, fc)
    shader = raster.Shader(mesh)
    if not a.textured:
        shader.mode, shader.fc = "face", fc
    dirs = [[0, 0.25, 1], [1, 0.35, 0.2], [-0.7, 0.6, -0.7], [0.2, -0.5, 1]]
    c, eyes = raster.frame_object(mesh.vertices, dirs=dirs)
    tiles = []
    for eye in eyes:
        r = raster.rasterize(mesh.vertices, mesh.faces, eye, c, a.size, a.size)
        tiles.append((shader.shade(r) * 255).astype(np.uint8))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    img = Image.fromarray(grid)
    d = ImageDraw.Draw(img)
    d.text((8, 8), a.title or f"{os.path.basename(a.mesh)}  parts={n}  faces={len(mesh.faces)}", fill=(0, 0, 0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    img.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
