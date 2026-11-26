"""Area-weighted agreement between two per-face labelings (Hungarian-matched).

uv run python tools/compare_labels.py MESH.glb A.npy B.npy [C.npy ...]   (compares each to A)
"""
import sys

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment


def agreement(a, b, area):
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    M = np.zeros((len(ua), len(ub)))
    np.add.at(M, (ia, ib), area)
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / area.sum()


if __name__ == "__main__":
    m = trimesh.load(sys.argv[1], force="mesh")
    area = m.area_faces
    A = np.load(sys.argv[2])
    for p in sys.argv[3:]:
        B = np.load(p)
        print(f"{p}: parts {A.max()+1} vs {B.max()+1}, area-weighted agreement {agreement(A, B, area):.4f}")
