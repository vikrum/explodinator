"""Face labels -> one GLB with one named node per part, plus parts.json.

Face-order convention (shared with every segmenter in this package)
-------------------------------------------------------------------
``labels[i]`` is the part label of face ``i`` of::

    trimesh.load(glb_path, force="mesh")

which (trimesh 5.x) is exactly ``trimesh.util.concatenate(scene.dump())`` where
``scene = trimesh.load_scene(glb_path)``: every mesh primitive instance in the
order of ``scene.graph.nodes_geometry`` with its world transform baked, faces
stacked in that order without reordering. ``load_primitives`` below returns the
same list (and asserts the face count matches) so per-primitive materials/UVs
can be preserved while labels index the concatenated face order. Labels < 0
mean "unassigned" and are absorbed into neighbouring parts.

Output GLB layout
-----------------
scene root
  part_00            (empty transform node, identity, world coordinates)
    part_00_surface[_<k>]  mesh: original faces of the part (UVs + material kept;
                           one child per source primitive that contributes faces)
    part_00_cap            mesh: triangulated caps over cut boundaries, material "cut"
  part_01 ...
Parts are numbered by surface area, largest first. Coordinates are untouched
(no recentering), so the assembled view is the original object.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch  # noqa: F401  (import before pymeshlab: avoids an OpenMP/libomp clash segfault)
import trimesh
from trimesh.visual.material import PBRMaterial

CUT_MATERIAL = PBRMaterial(
    name="cut",
    baseColorFactor=[158, 153, 145, 255],
    metallicFactor=0.0,
    roughnessFactor=0.9,
    doubleSided=True,
)


# --------------------------------------------------------------------------- io
def load_primitives(glb_path: str) -> list[trimesh.Trimesh]:
    """Mesh primitives in the face order of trimesh.load(glb, force='mesh')."""
    scene = trimesh.load_scene(glb_path)
    prims = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh)]
    if not prims:
        raise ValueError(f"no triangle meshes in {glb_path}")
    return prims


def load_concat(glb_path: str) -> trimesh.Trimesh:
    return trimesh.load(glb_path, force="mesh")


def geometry_concat(prims: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Geometry-only concatenation (same face order as util.concatenate, no visuals)."""
    vs, fs, off = [], [], 0
    for p in prims:
        vs.append(np.asarray(p.vertices))
        fs.append(np.asarray(p.faces) + off)
        off += len(p.vertices)
    return trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=False)


def weld(vertices: np.ndarray, faces: np.ndarray, tol_frac: float = 1e-6):
    """Position-only welding (ignores UV/normal seams). Returns (verts, faces)."""
    v = np.asarray(vertices, dtype=np.float64)
    ext = float(np.ptp(v, axis=0).max()) if len(v) else 1.0
    q = np.round(v / max(ext * tol_frac, 1e-12)).astype(np.int64)
    _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return v[idx], inv[np.asarray(faces)]


@dataclass
class Topology:
    verts: np.ndarray          # welded vertices
    faces: np.ndarray          # (F,3) welded indices
    edges_unique: np.ndarray   # (E,2)
    edge_faces: list           # per unique edge: list of face ids
    face_edges: np.ndarray     # (F,3) unique-edge id for each face side


def build_topology(vertices, faces) -> Topology:
    wv, wf = weld(vertices, faces)
    e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])  # (3F,2) side order
    es = np.sort(e, axis=1)
    uniq, inv = np.unique(es, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    F = len(wf)
    face_ids = np.tile(np.arange(F), 3)
    order = np.argsort(inv, kind="stable")
    splits = np.flatnonzero(np.diff(inv[order])) + 1
    groups = np.split(face_ids[order], splits)
    face_edges = inv.reshape(3, F).T
    return Topology(wv, wf, uniq, groups, face_edges)


def face_adjacency_pairs(topo: Topology) -> np.ndarray:
    """(N,2) face pairs sharing an edge (manifold or not; all pairs per edge)."""
    pairs = []
    for g in topo.edge_faces:
        if len(g) == 2:
            pairs.append(g)
        elif len(g) > 2:
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    pairs.append([g[i], g[j]])
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


# ----------------------------------------------------------------- label cleanup
def clean_labels(mesh: trimesh.Trimesh, labels: np.ndarray, min_area_frac: float = 0.005,
                 topo: Topology | None = None, smooth_iters: int = 2,
                 split_components: bool = True) -> np.ndarray:
    """1) unassigned (<0) faces take a neighbouring / nearest label; 2) majority
    smoothing over face adjacency; 3) each label split into connected pieces;
    4) pieces below min_area_frac of total area merge into their most-adjacent
    neighbour (by shared edge length; nearest part if disconnected).
    Returns contiguous labels 0..N-1 ordered by area (largest first)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    if len(labels) != len(mesh.faces):
        raise ValueError(f"labels has {len(labels)} entries, mesh has {len(mesh.faces)} faces")
    topo = topo or build_topology(mesh.vertices, mesh.faces)
    areas = mesh.area_faces
    total = float(areas.sum())
    pairs = face_adjacency_pairs(topo)
    # shared edge length per pair
    ev = topo.verts[topo.edges_unique]
    edge_len = np.linalg.norm(ev[:, 0] - ev[:, 1], axis=1)
    pair_len = []
    for eid, g in enumerate(topo.edge_faces):
        if len(g) == 2:
            pair_len.append(edge_len[eid])
        elif len(g) > 2:
            pair_len.extend([edge_len[eid]] * (len(g) * (len(g) - 1) // 2))
    pair_len = np.asarray(pair_len)
    centers = mesh.triangles_center

    # 1. unassigned faces: flood from neighbours, then nearest assigned face
    if (labels < 0).any():
        for _ in range(50):
            un = labels < 0
            if not un.any():
                break
            a, b = pairs[:, 0], pairs[:, 1]
            m = un[a] & ~un[b]
            labels[a[m]] = labels[b[m]]
            m = un[b] & ~un[a]
            labels[b[m]] = labels[a[m]]
        if (labels < 0).any() and (labels >= 0).any():
            from scipy.spatial import cKDTree
            ok = labels >= 0
            _, nn = cKDTree(centers[ok]).query(centers[~ok])
            labels[~ok] = labels[ok][nn]
        labels[labels < 0] = 0

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nF = len(labels)
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(nF, nF)).tocsr()
    A = (A + A.T).tocsr()

    # 2. majority smoothing over face adjacency (removes jaggies / speckle)
    for _ in range(smooth_iters):
        uniq, inv = np.unique(labels, return_inverse=True)
        if len(uniq) <= 1 or len(uniq) > 256:
            break
        onehot = coo_matrix((np.ones(nF), (np.arange(nF), inv)), shape=(nF, len(uniq))).tocsr()
        votes = (A @ onehot).toarray() + 0.5 * onehot.toarray()  # self vote breaks ties
        labels = uniq[np.argmax(votes, axis=1)]

    # 3. split each label into connected pieces so small fragments can be merged
    #    away; large pieces are re-joined to their original label afterwards
    orig_label = None
    if split_components:
        same = labels[pairs[:, 0]] == labels[pairs[:, 1]]
        p2 = pairs[same]
        S = coo_matrix((np.ones(len(p2)), (p2[:, 0], p2[:, 1])), shape=(nF, nF))
        _, comp = connected_components(S, directed=False)
        orig_label = np.zeros(comp.max() + 1, np.int64)
        orig_label[comp] = labels
        labels = comp.astype(np.int64)

    # 4. merge parts below threshold, smallest first, in batched rounds
    thresh = min_area_frac * total
    for _ in range(1000):
        uniq, inv = np.unique(labels, return_inverse=True)
        L = len(uniq)
        if L <= 1:
            break
        part_area = np.bincount(inv, weights=areas, minlength=L)
        small = part_area < thresh
        if not small.any():
            break
        la, lb = inv[pairs[:, 0]], inv[pairs[:, 1]]
        diff = la != lb
        W = coo_matrix((np.concatenate([pair_len[diff]] * 2),
                        (np.concatenate([la[diff], lb[diff]]), np.concatenate([lb[diff], la[diff]]))),
                       shape=(L, L)).tocsr()
        target = np.arange(L)
        order = np.flatnonzero(small)[np.argsort(part_area[small])]
        merged_into = set()
        for sidx in order:
            if sidx in merged_into:
                continue  # something merged into it this round; re-evaluate next round
            row = W.getrow(sidx)
            if row.nnz:
                t = int(row.indices[np.argmax(row.data)])
            else:  # disconnected: nearest other part by face centroid distance
                from scipy.spatial import cKDTree
                mine = inv == sidx
                if mine.all():
                    continue
                d, nn = cKDTree(centers[~mine]).query(centers[mine])
                t = int(inv[~mine][nn[np.argmin(d)]])
            if target[t] == sidx:
                continue  # avoid swap cycles
            target[sidx] = t
            merged_into.add(t)
        # resolve chains
        for _c in range(L):
            nt = target[target]
            if np.array_equal(nt, target):
                break
            target = nt
        if np.array_equal(target, np.arange(L)):
            break
        labels = uniq[target[inv]]
    if orig_label is not None:
        labels = orig_label[labels]

    # 5. contiguous, ordered by area desc
    uniq, inv = np.unique(labels, return_inverse=True)
    part_area = np.bincount(inv, weights=areas, minlength=len(uniq))
    order = np.argsort(-part_area, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[inv]


# ----------------------------------------------------------------------- capping
def _split_subcycles(seq):
    """Split a closed vertex walk that revisits vertices into simple cycles."""
    out, stack, pos = [], [], {}
    for v in seq:
        if v in pos:
            i = pos[v]
            cyc = stack[i:]
            for u in cyc[1:]:
                pos.pop(u, None)
            del stack[i + 1:]
            if len(cyc) >= 3:
                out.append(cyc)
        else:
            pos[v] = len(stack)
            stack.append(v)
    if len(stack) >= 3:
        out.append(stack)
    return out


def _boundary_loops(part_faces: np.ndarray):
    """Directed boundary loops of a face set (welded indices), following face
    winding a->b. Walks through pinch vertices are split into simple cycles.
    Returns list of (vertex index array, closed_ok)."""
    e = np.concatenate([part_faces[:, [0, 1]], part_faces[:, [1, 2]], part_faces[:, [2, 0]]])
    es = np.sort(e, axis=1)
    uniq, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True)
    bmask = cnt[inv.reshape(-1)] == 1
    bedges = e[bmask]
    nxt = defaultdict(list)
    for a, b in bedges:
        nxt[int(a)].append(int(b))
    used = set()
    loops = []
    for a0, b0 in bedges:
        a0, b0 = int(a0), int(b0)
        if (a0, b0) in used:
            continue
        walk = [a0]
        used.add((a0, b0))
        cur = b0
        ok = False
        for _ in range(len(bedges) + 1):
            if cur == a0:
                ok = True
                break
            walk.append(cur)
            cands = [n for n in nxt.get(cur, []) if (cur, n) not in used]
            if not cands:
                break
            n = cands[0]
            used.add((cur, n))
            cur = n
        for cyc in _split_subcycles(walk):
            loops.append((np.asarray(cyc), ok))
    return loops


def _loop_info(verts, loop):
    P = verts[loop]
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    c = P.mean(0)
    _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
    diam = float(np.ptp((P - c) @ vt[:2].T, axis=0).max()) if len(P) > 2 else 0.0
    return {"P": P, "perim": float(seg.sum()), "diam": diam, "c": c,
            "planarity": float(sv[-1] / max(sv[0], 1e-12))}


def _resample(P, n=64):
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], n, endpoint=False)
    idx = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(P) - 1)
    f = ((t - cum[idx]) / np.maximum(seg[idx], 1e-12))[:, None]
    return P[idx] * (1 - f) + np.roll(P, -1, 0)[idx] * f


def _loop_distance(Pa, Pb):
    from scipy.spatial import cKDTree
    da, _ = cKDTree(Pb).query(Pa)
    db, _ = cKDTree(Pa).query(Pb)
    return max(float(da.mean()), float(db.mean()))


def _stitch(verts, la, lb):
    """Band between two loops (zipper triangulation over original vertices).
    la is in boundary order; lb is re-ordered to run parallel to la."""
    A, B = verts[la], verts[lb]
    ra = _resample(A)
    best = None
    for rev in (False, True):
        Bo = B[::-1] if rev else B
        rb = _resample(Bo)
        for sh in range(len(rb)):
            d = np.linalg.norm(ra - np.roll(rb, -sh, 0), axis=1).sum()
            if best is None or d < best[0]:
                best = (d, rev, sh, rb)
    _, rev, sh, rb = best
    Bo = B[::-1] if rev else B
    start = int(np.argmin(np.linalg.norm(Bo - rb[sh], axis=1)))
    Bo = np.roll(Bo, -start, 0)
    a0 = int(np.argmin(np.linalg.norm(A - Bo[0], axis=1)))
    A = np.roll(A, -a0, 0)
    n, m = len(A), len(Bo)
    V = np.vstack([A, Bo])
    F = []
    i = j = 0
    while i < n or j < m:
        ai, ai1 = i % n, (i + 1) % n
        bj, bj1 = j % m, (j + 1) % m
        if j >= m or (i < n and np.linalg.norm(A[ai1] - Bo[bj]) <= np.linalg.norm(A[ai] - Bo[bj1])):
            F.append([ai1, ai, n + bj])
            i += 1
        else:
            F.append([ai, n + bj, n + bj1])
            j += 1
    return V, np.asarray(F)


def _cap_loop(verts: np.ndarray, loop: np.ndarray):
    """Triangulate a boundary loop. Returns (V,3) verts, (T,3) faces or None."""
    import mapbox_earcut as earcut
    from shapely.geometry import Polygon

    P = verts[loop]
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    xy = (P - c) @ vt[:2].T
    poly = Polygon(xy)
    if not poly.is_valid or poly.area <= 0:
        return None
    try:
        tri = earcut.triangulate_float64(xy.astype(np.float64), np.array([len(xy)], dtype=np.uint32))
    except Exception:
        return None
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0:
        return None
    # The cap must traverse the loop opposite to the part's boundary direction.
    signed = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    t = xy[tri]
    tri_signed = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
    if np.sign(tri_signed.sum()) == np.sign(signed):
        tri = tri[:, ::-1]
    return P.copy(), tri


def _cap_pymeshlab(verts: np.ndarray, part_faces: np.ndarray, loop: np.ndarray):
    """Fallback: meshlab close holes, keep only new faces lying on this loop."""
    try:
        import pymeshlab
    except ImportError:
        return None
    # only the faces around this loop (fast on big meshes)
    near = np.isin(part_faces, loop).any(axis=1)
    ring = np.unique(part_faces[near])
    part_faces = part_faces[np.isin(part_faces, ring).any(axis=1)]
    used = np.unique(part_faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(verts[used], remap[part_faces]))
    try:
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_close_holes(maxholesize=max(30, 4 * len(loop)), selfintersection=False, refinehole=False)
    except Exception:
        return None
    m = ms.current_mesh()
    V, Fn = m.vertex_matrix(), m.face_matrix()
    # new faces = faces whose vertices are all loop vertices (matched by position)
    from scipy.spatial import cKDTree
    lp = verts[loop]
    d, nn = cKDTree(lp).query(V)
    on_loop = d < 1e-9 + 1e-7 * float(np.ptp(verts, axis=0).max())
    keep = on_loop[Fn].all(axis=1)
    # exclude faces that already existed
    orig = {tuple(sorted(f)) for f in remap[part_faces].tolist()}
    keep &= np.array([tuple(sorted(f)) not in orig for f in Fn.tolist()], dtype=bool)
    if not keep.any():
        return None
    tri = nn[Fn[keep]]
    return lp.copy(), tri


def winding_numbers(V: np.ndarray, F: np.ndarray, Q: np.ndarray, chunk: int = 4_000_000) -> np.ndarray:
    """Generalized winding number of query points Q w.r.t. triangle soup (V,F)
    (Van Oosterom-Strackee solid angles), torch on MPS if available."""
    import torch
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    T = torch.tensor(np.asarray(V)[np.asarray(F)], dtype=torch.float32, device=dev)  # (F,3,3)
    Qt = torch.tensor(np.asarray(Q), dtype=torch.float32, device=dev)
    out = torch.zeros(len(Qt), dtype=torch.float32, device=dev)
    qstep = max(1, chunk // max(len(T), 1))
    for q0 in range(0, len(Qt), qstep):
        q = Qt[q0:q0 + qstep]
        a = T[None, :, 0] - q[:, None]
        b = T[None, :, 1] - q[:, None]
        c = T[None, :, 2] - q[:, None]
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        det = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out[q0:q0 + qstep] = (2 * torch.atan2(det, den)).sum(-1) / (4 * np.pi)
    return out.cpu().numpy()


def _cap_lies_on_surface(res, info, tree, frac, n=400, seed=0):
    from scipy.spatial import cKDTree
    V, F = res
    tm = trimesh.Trimesh(V, F, process=False)
    if tm.area <= 0:
        return False
    pts, _ = trimesh.sample.sample_surface(tm, n, seed=seed)
    # interior samples only (away from the loop itself)
    dl, _ = cKDTree(info["P"]).query(pts)
    inner = pts[dl > 0.15 * info["diam"]]
    if len(inner) < 10:
        return False
    d, _ = tree.query(inner)
    return float(np.median(d)) < frac * info["diam"]


def cap_part(topo: Topology, part_face_ids: np.ndarray, cut_edge_mask: np.ndarray,
             min_cut_frac: float = 0.5, edge_index: dict | None = None,
             pair_ratio: float = 0.35, surface_tree=None, on_surface_frac: float = 0.06,
             solid_mesh=None):
    """Close the cut boundaries of one part. Only loops whose edges are mostly cut
    edges (shared with a face of another label) are treated; original holes are
    left alone. Two cut loops that run parallel and close together (e.g. the front
    and back rims where a lens met the frame) are joined by a stitched band; a lone
    loop (e.g. a temple cross-section) gets a planar-projected earcut disc, falling
    back to meshlab close-holes, then a centroid fan. Returns (trimesh|None, stats)."""
    pf = topo.faces[part_face_ids]
    loops = _boundary_loops(pf)
    if edge_index is None and loops:
        edge_index = {tuple(e): i for i, e in enumerate(topo.edges_unique.tolist())}
    stats = {"loops": len(loops), "cut_loops": 0, "bands": 0, "discs": 0, "fallback": 0,
             "fan": 0, "skipped_orig": 0, "skipped_on_surface": 0, "skipped_outside": 0}
    cut = []
    for loop, ok in loops:
        ed = np.stack([loop, np.roll(loop, -1)], axis=1)
        ids = [edge_index.get(tuple(sorted(x))) for x in ed.tolist()]
        frac = np.mean([cut_edge_mask[i] if i is not None else False for i in ids])
        if frac < min_cut_frac:
            stats["skipped_orig"] += 1
            continue
        cut.append((loop, ok, _loop_info(topo.verts, loop)))
    stats["cut_loops"] = len(cut)
    # pair loops into bands
    cand = []
    for i in range(len(cut)):
        for j in range(i + 1, len(cut)):
            ii, jj = cut[i][2], cut[j][2]
            if len(cut[i][0]) < 4 or len(cut[j][0]) < 4:
                continue
            pr = max(ii["perim"], jj["perim"]) / max(min(ii["perim"], jj["perim"]), 1e-12)
            if pr > 1.8:
                continue
            if np.linalg.norm(ii["c"] - jj["c"]) > 0.5 * max(ii["diam"], jj["diam"]):
                continue
            d = _loop_distance(ii["P"], jj["P"])
            if d < pair_ratio * min(ii["diam"], jj["diam"]):
                cand.append((d, i, j))
    cand.sort()
    paired = {}
    for d, i, j in cand:
        if i not in paired and j not in paired:
            paired[i], paired[j] = j, i
    Vs, Fs, off = [], [], 0
    pending = []

    def add(V, F):
        nonlocal off
        Vs.append(V); Fs.append(F + off); off += len(V)

    for i, (loop, ok, info) in enumerate(cut):
        if i in paired:
            j = paired[i]
            if j < i:
                continue
            V, F = _stitch(topo.verts, loop, cut[j][0])
            add(V, F)
            stats["bands"] += 1
            continue
        res = _cap_loop(topo.verts, loop)
        if res is not None:
            stats["discs"] += 1
        else:
            res = _cap_pymeshlab(topo.verts, pf, loop)
            if res is not None:
                stats["fallback"] += 1
        if res is None:  # last resort: centroid fan
            P = topo.verts[loop]
            n = len(P)
            res = (np.vstack([P, P.mean(axis=0)]),
                   np.stack([np.roll(np.arange(n), -1), np.arange(n), np.full(n, n)], axis=1))
            stats["fan"] += 1
        if surface_tree is not None and _cap_lies_on_surface(res, info, surface_tree, on_surface_frac):
            # the cap would duplicate existing surface (e.g. the frame's lens opening is
            # covered by the lens): the cut ran through a sheet, not a solid -> leave open
            stats["skipped_on_surface"] += 1
            continue
        pending.append(res)
    # winding-number test for all candidate caps at once: keep caps whose interior
    # lies inside the solid; caps spanning empty space (cut ran along a sheet or an
    # opening) are dropped
    if pending and solid_mesh is not None:
        qs, owner = [], []
        for ci, (Vc, Fc) in enumerate(pending):
            tmc = trimesh.Trimesh(Vc, Fc, process=False)
            if tmc.area > 0:
                q, _ = trimesh.sample.sample_surface(tmc, 48, seed=0)
                qs.append(q); owner.append(np.full(len(q), ci))
        keep = np.ones(len(pending), bool)
        if qs:
            w = np.abs(winding_numbers(solid_mesh.vertices, solid_mesh.faces, np.vstack(qs)))
            owner = np.concatenate(owner)
            for ci in np.unique(owner):
                if np.median(w[owner == ci]) < 0.6:
                    keep[ci] = False
                    stats["skipped_outside"] += 1
        pending = [p for p, k in zip(pending, keep) if k]
    for res in pending:
        add(*res)
    if not Vs:
        return None, stats
    cap = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=False)
    cap.visual = trimesh.visual.TextureVisuals(material=CUT_MATERIAL)
    return cap, stats


# ------------------------------------------------------------------------ export
def build_parts(glb_path: str, labels: np.ndarray, out_dir: str, min_area_frac: float = 0.005,
                cap: bool = True, out_name: str = "parts.glb", smooth_iters: int = 2,
                split_components: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    prims = load_primitives(glb_path)
    counts = [len(p.faces) for p in prims]
    concat = geometry_concat(prims)
    labels = np.asarray(labels).reshape(-1)
    if len(labels) != sum(counts):
        raise ValueError(f"labels length {len(labels)} != face count {sum(counts)} "
                         f"(convention: trimesh.load(glb, force='mesh') face order)")
    return build_parts_from_prims(prims, concat, labels, out_dir, min_area_frac, cap, out_name,
                                  smooth_iters, split_components)


def build_parts_from_prims(prims, concat, labels, out_dir, min_area_frac=0.005, cap=True,
                           out_name="parts.glb", smooth_iters=2, split_components=True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    counts = [len(p.faces) for p in prims]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    topo = build_topology(concat.vertices, concat.faces)
    lab = clean_labels(concat, labels, min_area_frac, topo, smooth_iters=smooth_iters,
                       split_components=split_components)
    n_parts = int(lab.max()) + 1

    # cut edges: an edge whose incident faces carry more than one label
    cut_edge = np.zeros(len(topo.edges_unique), dtype=bool)
    for eid, g in enumerate(topo.edge_faces):
        if len(g) >= 2 and len(set(lab[g].tolist())) > 1:
            cut_edge[eid] = True

    edge_index = {tuple(e): i for i, e in enumerate(topo.edges_unique.tolist())} if cap else None
    surface_tree = None
    if cap and n_parts > 1:
        from scipy.spatial import cKDTree
        sp, _ = trimesh.sample.sample_surface(concat, 300_000, seed=0)
        surface_tree = cKDTree(np.vstack([sp, concat.vertices]))
    areas = concat.area_faces
    total = float(areas.sum())
    centers = concat.triangles_center
    scene = trimesh.Scene()
    parts_meta, cap_stats = [], []
    for p in range(n_parts):
        name = f"part_{p:02d}"
        scene.graph.update(frame_from=scene.graph.base_frame, frame_to=name, matrix=np.eye(4))
        fids = np.flatnonzero(lab == p)
        k = 0
        pv = []
        for i, prim in enumerate(prims):
            local = fids[(fids >= offsets[i]) & (fids < offsets[i + 1])] - offsets[i]
            if len(local) == 0:
                continue
            sub = prim.submesh([local], append=False, repair=False)[0]
            sub.remove_unreferenced_vertices()
            geom = f"{name}_surface" + (f"_{k}" if k else "")
            scene.add_geometry(sub, node_name=geom, geom_name=geom, parent_node_name=name)
            pv.append(sub.vertices)
            k += 1
        capm = None
        if cap and n_parts > 1:
            capm, st = cap_part(topo, fids, cut_edge, edge_index=edge_index,
                                surface_tree=surface_tree, solid_mesh=concat)
            cap_stats.append({"id": name, **st})
            if capm is not None:
                scene.add_geometry(capm, node_name=f"{name}_cap", geom_name=f"{name}_cap",
                                   parent_node_name=name)
        a = float(areas[fids].sum())
        c = (centers[fids] * areas[fids, None]).sum(0) / max(a, 1e-20)
        allv = np.vstack(pv + ([capm.vertices] if capm is not None else []))
        parts_meta.append({
            "id": name,
            "face_count": int(len(fids)),
            "area": a,
            "area_frac": a / total if total > 0 else 0.0,
            "centroid": c.tolist(),
            "bbox_min": allv.min(0).tolist(),
            "bbox_max": allv.max(0).tolist(),
            "has_cap": capm is not None,
        })

    obj_c = (centers * areas[:, None]).sum(0) / max(total, 1e-20)
    obj_r = float(np.linalg.norm(concat.vertices - obj_c, axis=1).max())
    glb_out = os.path.join(out_dir, out_name)
    scene.export(glb_out)
    meta = {
        "parts": parts_meta,
        "object_centroid": obj_c.tolist(),
        "object_radius": obj_r,
        "bbox_min": concat.vertices.min(0).tolist(),
        "bbox_max": concat.vertices.max(0).tolist(),
        "n_parts": n_parts,
        "source_face_count": int(len(concat.faces)),
        "up_axis": "+Y (glTF)",
        "node_layout": "part_XX empty node -> children part_XX_surface[_k] (textured) and part_XX_cap (material 'cut')",
        "cap_stats": cap_stats,
    }
    json_out = os.path.join(out_dir, "parts.json")
    with open(json_out, "w") as f:
        json.dump(meta, f, indent=1)
    np.save(os.path.join(out_dir, "labels_final.npy"), lab.astype(np.int32))
    return {"glb_path": glb_out, "parts_json_path": json_out, "n_parts": n_parts}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("labels")
    ap.add_argument("out_dir")
    ap.add_argument("--min-area-frac", type=float, default=0.005)
    a = ap.parse_args()
    print(build_parts(a.glb, np.load(a.labels), a.out_dir, a.min_area_frac))
