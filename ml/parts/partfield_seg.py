"""PartField (nv-tlabs/PartField, vendored in ./partfield, NVIDIA non-commercial
licence) running on MPS/CPU without Lightning or torch_scatter.

features(mesh) -> (F, 448) per-face features (mean of triplane features sampled at
random points inside each face, as in partfield_inference.py), then
cluster(...) -> agglomerative (Ward, face-adjacency connectivity + MST bridging of
disconnected components, as in run_part_clustering.py --use_agglo --option 1).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so `partfield.model...` imports resolve

CKPT_REPO = "mikaelaangel/partfield-ckpt"
CKPT_FILE = "model_objaverse.ckpt"


class PartFieldModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder
        from partfield.model.triplane import TriplaneTransformer
        self.cfg = cfg
        self.triplane_transformer = TriplaneTransformer(
            input_dim=cfg.triplane_channels_low * 2, transformer_dim=1024, transformer_layers=6,
            transformer_heads=8, triplane_low_res=32, triplane_high_res=128,
            triplane_dim=cfg.triplane_channels_high)
        self.pvcnn = TriPlanePC2Encoder(cfg.pvcnn, device="cpu", shape_min=-1, shape_length=2,
                                        use_2d_feat=False)

    @torch.no_grad()
    def part_planes(self, pc: torch.Tensor) -> torch.Tensor:
        planes = self.triplane_transformer(self.pvcnn(pc, pc))
        _, part = torch.split(planes, [64, planes.shape[2] - 64], dim=2)
        return part


def load_model(device: torch.device):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(CKPT_REPO, CKPT_FILE)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["hyper_parameters"]["cfg"]
    model = PartFieldModel(cfg)
    sd = {k: v for k, v in ck["state_dict"].items() if k.startswith(("pvcnn.", "triplane_transformer."))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"PartField weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device).eval()


def normalize(V: np.ndarray) -> np.ndarray:
    bbmin, bbmax = V.min(0), V.max(0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * 0.9 / (bbmax - bbmin).max()
    return (V - center) * scale


@torch.no_grad()
def face_features(model, mesh: trimesh.Trimesh, device, n_pc=100_000, max_samples=3_000_000,
                  seed=0, chunk=200_000) -> np.ndarray:
    from partfield.model.PVCNN.encoder_pc import sample_triplane_feat
    V = normalize(np.asarray(mesh.vertices, dtype=np.float64))
    F = np.asarray(mesh.faces)
    m = trimesh.Trimesh(V, F, process=False)
    rng = np.random.default_rng(seed)
    pc, _ = trimesh.sample.sample_surface(m, n_pc, seed=int(rng.integers(1 << 31)))
    pc_t = torch.tensor(pc, dtype=torch.float32, device=device)[None]
    planes = model.part_planes(pc_t)
    nppf = int(np.clip(max_samples // max(len(F), 1), 4, 64))
    # random barycentric samples per face (Kaolin-style, like upstream)
    u = np.sqrt(rng.random((len(F), nppf, 1)))
    v = rng.random((len(F), nppf, 1))
    tri = V[F]  # (F,3,3)
    out = []
    fchunk = max(1, chunk // nppf)
    for f0 in range(0, len(F), fchunk):
        t = tri[f0:f0 + fchunk]
        uu, vv = u[f0:f0 + fchunk], v[f0:f0 + fchunk]
        pts = (1 - uu) * t[:, None, 0] + uu * (1 - vv) * t[:, None, 1] + uu * vv * t[:, None, 2]
        pts_t = torch.tensor(pts.reshape(1, -1, 3), dtype=torch.float32, device=device)
        feat = sample_triplane_feat(planes, pts_t)  # 1, n*nppf, 448
        out.append(feat.reshape(-1, nppf, feat.shape[-1]).mean(1).float().cpu())
    return torch.cat(out).numpy(), nppf


def face_connectivity(mesh: trimesh.Trimesh, k=10):
    """Shared-edge face adjacency (position-welded) + MST bridges between components."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from scipy.spatial import cKDTree

    import postprocess
    topo = postprocess.build_topology(mesh.vertices, mesh.faces)
    pairs = postprocess.face_adjacency_pairs(topo)
    n = len(mesh.faces)
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    ncomp, comp = connected_components(A, directed=False)
    if ncomp > 1:
        c = mesh.triangles_center
        d, idx = cKDTree(c).query(c, k=min(k, n))
        rows = np.repeat(np.arange(n), idx.shape[1])
        G = coo_matrix((d.ravel() + 1e-12, (rows, idx.ravel())), shape=(n, n)).tocsr()
        # contract to component graph: keep shortest knn edge between each component pair
        ci, cj = comp[rows], comp[idx.ravel()]
        m = ci != cj
        if m.any():
            w = d.ravel()[m] + 1e-12
            r, cidx = rows[m], idx.ravel()[m]
            order = np.argsort(w)
            cim, cjm = ci[m], cj[m]
            best = {}
            for o in order:
                key = (int(min(cim[o], cjm[o])), int(max(cim[o], cjm[o])))
                if key not in best:
                    best[key] = (w[o], r[o], cidx[o])
            keys = np.array(list(best.keys()))
            vals = np.array([best[kk][0] for kk in best])
            CG = coo_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(ncomp, ncomp))
            T = minimum_spanning_tree(CG).tocoo()
            br, bc = [], []
            for a, b in zip(T.row, T.col):
                _, fa, fb = best[(int(min(a, b)), int(max(a, b)))]
                br += [fa, fb]; bc += [fb, fa]
            A = A + coo_matrix((np.ones(len(br)), (br, bc)), shape=(n, n)).tocsr()
        ncomp2, _ = connected_components(A, directed=False)
        if ncomp2 > 1:  # knn graph itself disconnected: chain components by nearest centroid
            ncomp2, comp2 = connected_components(A, directed=False)
            cents = np.array([c[comp2 == i].mean(0) for i in range(ncomp2)])
            reps = np.array([np.flatnonzero(comp2 == i)[0] for i in range(ncomp2)])
            for i in range(1, ncomp2):
                A = A + coo_matrix(([1, 1], ([reps[0], reps[i]], [reps[i], reps[0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A.tocsr(), ncomp


def agglo_tree(feat: np.ndarray, conn, max_leaves=40_000):
    """Ward tree over faces. For huge meshes, a first Ward pass with early stop
    reduces to `max_leaves` connected super-faces; the full tree is then built on
    their mean features. Returns (children, leaf_of_face, n_leaves)."""
    from sklearn.cluster import AgglomerativeClustering
    n = len(feat)
    if n > max_leaves:
        pre = AgglomerativeClustering(n_clusters=max_leaves, connectivity=conn, linkage="ward",
                                      compute_full_tree=False).fit(feat)
        leaf = pre.labels_
        nl = leaf.max() + 1
        cnt = np.bincount(leaf, minlength=nl)[:, None]
        sfeat = np.zeros((nl, feat.shape[1]))
        np.add.at(sfeat, leaf, feat)
        sfeat /= np.maximum(cnt, 1)
        from scipy.sparse import coo_matrix
        C = conn.tocoo()
        S = coo_matrix((np.ones(len(C.row)), (leaf[C.row], leaf[C.col])), shape=(nl, nl)).tocsr()
        S.setdiag(0); S.eliminate_zeros()
        feat2, conn2 = sfeat, S
    else:
        leaf = np.arange(n)
        feat2, conn2 = feat, conn
    ac = AgglomerativeClustering(n_clusters=1, connectivity=conn2, linkage="ward",
                                 compute_full_tree=True).fit(feat2)
    return ac.children_, leaf, len(feat2)


def cut_tree(children, leaf, n_leaves, k):
    from sklearn.cluster._agglomerative import _hc_cut
    k = int(max(1, min(k, n_leaves)))
    lab = _hc_cut(k, children, n_leaves)
    return lab[leaf]


class PartFieldSegmenter:
    def __init__(self, device: torch.device):
        t = time.time()
        self.device = device
        self.model = load_model(device)
        self.load_s = time.time() - t

    def segment(self, mesh: trimesh.Trimesh, k: int = 8, out_dir: str | None = None,
                k_range=(2, 20)):
        tm = {}
        t = time.time()
        feat, nppf = face_features(self.model, mesh, self.device)
        if self.device.type == "mps":
            torch.mps.synchronize()
        tm["features_s"] = time.time() - t
        t = time.time()
        featn = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-9)
        conn, ncomp = face_connectivity(mesh)
        tm["adjacency_s"] = time.time() - t
        t = time.time()
        children, leaf, nl = agglo_tree(featn, conn)
        tm["agglo_s"] = time.time() - t
        labels = cut_tree(children, leaf, nl, k)
        extra = {"n_components": int(ncomp), "points_per_face": nppf, "n_leaves": int(nl)}
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, "partfield_feat.npy"), feat.astype(np.float16))
            alt = {}
            for kk in range(k_range[0], k_range[1] + 1):
                p = os.path.join(out_dir, f"labels_k{kk:02d}.npy")
                np.save(p, cut_tree(children, leaf, nl, kk).astype(np.int32))
                alt[kk] = p
            extra["labels_by_k"] = alt
        return labels.astype(np.int32), tm, extra
