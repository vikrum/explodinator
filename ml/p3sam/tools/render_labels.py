"""Render a per-face label array onto a mesh from 4 views (painter's algorithm) -> PNG.

uv run python tools/render_labels.py MESH.glb LABELS.npy OUT.png
Faces are those of trimesh.load(MESH, force='mesh').
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0] + "/src")
from p3sam_mac.segment import _palette  # noqa: E402


def rot(az, el):
    az, el = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return Rx @ Rz


def main(mesh_path, labels_path, out_png, title=None):
    m = trimesh.load(mesh_path, force="mesh")
    lab = np.load(labels_path)
    assert len(lab) == len(m.faces), (len(lab), len(m.faces))
    n = int(lab.max()) + 1
    pal = _palette(max(n, 1)) / 255.0
    base = np.where(lab[:, None] >= 0, pal[np.clip(lab, 0, None)], 0.2)
    v = m.vertices - m.bounds.mean(0)
    v = v / np.abs(v).max()
    # glTF is Y-up: rotate to Z-up for the view helper
    v = v @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).T
    views = [(0, -90 + 10), (90, -80), (35, -60), (180, -80)]
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.4))
    for ax, (az, el) in zip(axs, views):
        R = rot(az, el)
        p = v @ R.T
        tri = p[m.faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        shade = 0.45 + 0.55 * np.abs(nrm[:, 2])
        order = np.argsort(tri[:, :, 2].mean(1))
        pc = PolyCollection(tri[order, :, :2], facecolors=np.clip(base[order] * shade[order, None], 0, 1),
                            edgecolors="none")
        ax.add_collection(pc)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle(title or f"{mesh_path}  parts={n}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)


if __name__ == "__main__":
    main(*sys.argv[1:4], *(sys.argv[4:5]))
