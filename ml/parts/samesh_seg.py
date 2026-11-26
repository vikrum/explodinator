"""SAMesh-style mesh segmentation (after gtangg12/samesh): render views with a
face-ID buffer (software rasterizer, headless), SAM 2.1 automatic masks on the
shaded renders, lift masks to faces, match regions across views (overlap graph +
Louvain communities), vote per face, smooth, fill unseen faces by neighbours.
"""

from __future__ import annotations

import os
import time

import numpy as np
import trimesh
from PIL import Image

import postprocess
import raster


def _view_partition(masks, fg):
    """Paint masks large->small so the finest mask wins; -1 = unpainted foreground."""
    lab = np.full(fg.shape, -1, np.int32)
    order = sorted(range(len(masks)), key=lambda i: -masks[i]["mask"].sum())
    for i in order:
        lab[masks[i]["mask"] & fg] = i
    return lab


def segment(mesh: trimesh.Trimesh, sam, n_views: int = 16, size: int = 640, k: int | None = None,
            points_per_side: int = 24, max_mask_frac: float = 0.6, overlap_thresh: float = 0.5,
            resolution: float = 1.0, out_dir: str | None = None, seed: int = 0):
    tm = {}
    t0 = time.time()
    F = len(mesh.faces)
    shader = raster.Shader(mesh)
    c, eyes = raster.frame_object(mesh.vertices, n_views=n_views)
    area = mesh.area_faces
    views = []
    for vi, eye in enumerate(eyes):
        r = raster.rasterize(mesh.vertices, mesh.faces, eye, c, size, size)
        img = (shader.shade(r) * 255).astype(np.uint8)
        views.append((r["face_id"], img))
        if out_dir:
            os.makedirs(os.path.join(out_dir, "views"), exist_ok=True)
            Image.fromarray(img).save(os.path.join(out_dir, "views", f"view_{vi:02d}.png"))
    tm["render_s"] = time.time() - t0

    t0 = time.time()
    regions = []  # (view, face_ids, pixel_counts)
    vis = np.zeros((len(views), F), np.float32)
    for vi, (fid, img) in enumerate(views):
        fg = fid >= 0
        if fg.sum() < 50:
            continue
        vis[vi] = np.bincount(fid[fg], minlength=F)
        masks = sam.auto_masks(Image.fromarray(img), points_per_side=points_per_side, valid=fg)
        fgn = fg.sum()
        masks = [m for m in masks if (m["mask"] & fg).sum() < max_mask_frac * fgn
                 and (m["mask"] & fg).sum() >= 0.002 * fgn]
        part = _view_partition(masks, fg)
        sel = part >= 0
        if not sel.any():
            continue
        # pixel counts per (mask, face) -> each face to its dominant mask in this view
        key = part[sel].astype(np.int64) * F + fid[sel]
        uk, cnt = np.unique(key, return_counts=True)
        mi, fi = uk // F, uk % F
        order = np.lexsort((-cnt, fi))
        first = np.ones(len(order), bool)
        first[1:] = fi[order][1:] != fi[order][:-1]
        win = order[first]
        # a face only belongs if its dominant mask covers most of its visible pixels
        ok = cnt[win] >= 0.5 * vis[vi, fi[win]]
        win = win[ok]
        for m in np.unique(mi[win]):
            w = win[mi[win] == m]
            regions.append((vi, fi[w], cnt[w]))
    tm["sam_s"] = time.time() - t0

    t0 = time.time()
    R = len(regions)
    if R == 0:
        return np.zeros(F, np.int32), tm, {"n_regions": 0}
    from scipy.sparse import csr_matrix
    rows = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(regions)])
    cols = np.concatenate([r[1] for r in regions])
    M = csr_matrix((area[cols], (rows, cols)), shape=(R, F))  # area-weighted membership
    Mb = csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(R, F))
    inter = (M @ Mb.T).toarray()  # area of faces shared by r and s
    visb = csr_matrix((vis > 0).astype(np.float32))
    mvis = (M @ visb.T).toarray()  # area of region r visible in view j
    rview = np.array([r[0] for r in regions])
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(R))
    for i in range(R):
        for j in range(i + 1, R):
            if rview[i] == rview[j] or inter[i, j] <= 0:
                continue
            denom = min(mvis[i, rview[j]], mvis[j, rview[i]])
            if denom <= 0:
                continue
            ov = inter[i, j] / denom
            if ov > overlap_thresh:
                G.add_edge(i, j, weight=float(ov))
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    rc = np.zeros(R, np.int64)
    for ci, cm in enumerate(comms):
        rc[list(cm)] = ci
    # face votes: pixel counts per community
    vrows = np.concatenate([np.full(len(r[1]), rc[i]) for i, r in enumerate(regions)])
    vals = np.concatenate([r[2] for r in regions]).astype(np.float64)
    V = csr_matrix((vals, (cols, vrows)), shape=(F, len(comms))).toarray()
    labels = np.where(V.sum(1) > 0, V.argmax(1), -1)
    tm["merge_s"] = time.time() - t0

    t0 = time.time()
    labels = postprocess.clean_labels(mesh, labels, min_area_frac=0.002, smooth_iters=3)
    if k is not None and labels.max() + 1 > k:
        labels = merge_to_k(mesh, labels, k)
    tm["cleanup_s"] = time.time() - t0
    extra = {"n_regions": int(R), "n_communities": len(comms), "n_views": len(views),
             "unseen_faces": int((V.sum(1) == 0).sum())}
    return labels.astype(np.int32), tm, extra


def merge_to_k(mesh, labels, k):
    """Greedy: merge the smallest part into its most-adjacent neighbour until k remain."""
    topo = postprocess.build_topology(mesh.vertices, mesh.faces)
    pairs = postprocess.face_adjacency_pairs(topo)
    area = mesh.area_faces
    labels = labels.copy()
    while labels.max() + 1 > k:
        n = labels.max() + 1
        pa = np.bincount(labels, weights=area, minlength=n)
        s = int(np.argmin(pa))
        la, lb = labels[pairs[:, 0]], labels[pairs[:, 1]]
        b = ((la == s) & (lb != s)) | ((lb == s) & (la != s))
        if b.any():
            other = np.where(la[b] == s, lb[b], la[b])
            t = int(np.bincount(other, minlength=n).argmax())
        else:
            t = int(np.argsort(pa)[1])
        labels[labels == s] = t
        _, labels = np.unique(labels, return_inverse=True)
    return labels
