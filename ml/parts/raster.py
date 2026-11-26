"""Headless software rasterizer (torch, CPU) producing face-ID / depth / barycentric
buffers plus simple shaded colour renders. No OpenGL, works anywhere.

Convention: camera looks from `eye` at `target`; image row 0 is the top. face_id = -1
for background.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import trimesh


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(x, dtype=np.float64) for x in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    if abs(np.dot(f, up / np.linalg.norm(up))) > 0.999:
        up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.9 else np.array([1.0, 0, 0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, u, -f])  # world -> camera (camera looks down -z)
    return R, eye


def sphere_views(n: int, elev_deg=(-20, 25, 60)):
    """Roughly uniform viewpoints (unit directions) at a few elevations."""
    dirs = []
    rings = len(elev_deg)
    per = [max(1, round(n * w)) for w in ([0.3, 0.45, 0.25] if rings == 3 else [1 / rings] * rings)]
    while sum(per) > n:
        per[int(np.argmax(per))] -= 1
    while sum(per) < n:
        per[int(np.argmin(per))] += 1
    for e, k in zip(elev_deg, per):
        el = math.radians(e)
        off = (hash(e) % 7) / 7.0
        for i in range(k):
            az = 2 * math.pi * (i + off * 0.5) / k
            dirs.append([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    return np.asarray(dirs)


def rasterize(V: np.ndarray, F: np.ndarray, eye, target, W=512, H=512, fov_deg=35.0,
              up=(0, 1, 0), cull_backfaces=False):
    """Returns dict(face_id (H,W) int64, depth (H,W) float32 (inf bg), bary (H,W,3))."""
    R, e = look_at(eye, target, up)
    Vc = (np.asarray(V, dtype=np.float64) - e) @ R.T
    z = -Vc[:, 2]  # positive depth in front
    fpix = 0.5 * H / math.tan(math.radians(fov_deg) / 2)
    zs = np.maximum(z, 1e-6)
    px = W / 2 + fpix * Vc[:, 0] / zs
    py = H / 2 - fpix * Vc[:, 1] / zs
    P = torch.from_numpy(np.stack([px, py], 1)).float()
    Z = torch.from_numpy(z).float()
    Ft = torch.from_numpy(np.asarray(F, dtype=np.int64))
    tri = P[Ft]  # (T,3,2)
    tz = Z[Ft]
    valid = (tz > 1e-4).all(1)
    if cull_backfaces:
        a = (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1])
        valid &= a < 0  # y flipped -> CCW in world appears CW in pixel coords
    mn = tri.min(1).values.floor()
    mx = tri.max(1).values.ceil()
    valid &= (mx[:, 0] >= 0) & (mx[:, 1] >= 0) & (mn[:, 0] < W) & (mn[:, 1] < H)
    ids = torch.nonzero(valid).squeeze(1)
    size = (mx - mn).max(1).values.clamp(min=1)
    zmax = float(tz[valid].max()) if valid.any() else 1.0
    best = torch.full((H * W,), torch.iinfo(torch.int64).max, dtype=torch.int64)
    nF = len(F)
    idbits = max(1, int(nF).bit_length())
    assert idbits <= 31
    S = 1
    remaining = ids
    while len(remaining):
        sel = remaining[size[remaining] <= S]
        remaining = remaining[size[remaining] > S]
        if S >= 4096:
            sel = torch.cat([sel, remaining]); remaining = remaining[:0]
        if len(sel):
            g = torch.arange(S + 1)
            gy, gx = torch.meshgrid(g, g, indexing="ij")
            off = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1).float()  # (K,2)
            K = off.shape[0]
            chunk = max(1, 8_000_000 // K)
            for c0 in range(0, len(sel), chunk):
                s = sel[c0:c0 + chunk]
                t = tri[s]
                base = mn[s]
                pix = base[:, None, :] + off[None] + 0.5  # pixel centres (n,K,2)
                v0, v1, v2 = t[:, 0][:, None], t[:, 1][:, None], t[:, 2][:, None]
                d = (v1[..., 0] - v0[..., 0]) * (v2[..., 1] - v0[..., 1]) - (v2[..., 0] - v0[..., 0]) * (v1[..., 1] - v0[..., 1])
                w0 = (v1[..., 0] - pix[..., 0]) * (v2[..., 1] - pix[..., 1]) - (v2[..., 0] - pix[..., 0]) * (v1[..., 1] - pix[..., 1])
                w1 = (v2[..., 0] - pix[..., 0]) * (v0[..., 1] - pix[..., 1]) - (v0[..., 0] - pix[..., 0]) * (v2[..., 1] - pix[..., 1])
                dd = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
                b0, b1 = w0 / dd, w1 / dd
                b2 = 1 - b0 - b1
                eps = -1e-5
                inside = (b0 >= eps) & (b1 >= eps) & (b2 >= eps) & (d.abs() >= 1e-12)
                ix = (pix[..., 0] - 0.5).long()
                iy = (pix[..., 1] - 0.5).long()
                inside &= (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
                if not inside.any():
                    continue
                zz = tz[s]
                # perspective-correct depth: 1/z interpolated linearly in screen space
                invz = b0 / zz[:, 0:1] + b1 / zz[:, 1:2] + b2 / zz[:, 2:3]
                depth = 1.0 / invz.clamp(min=1e-9)
                q = (depth / (zmax * 1.01) * ((1 << (62 - idbits)) - 1)).long().clamp(0, (1 << (62 - idbits)) - 1)
                key = (q << idbits) | s[:, None].expand_as(q)
                flat = (iy * W + ix)[inside]
                best.scatter_reduce_(0, flat, key[inside], reduce="amin")
        S *= 2
    hit = best != torch.iinfo(torch.int64).max
    fid = torch.where(hit, best & ((1 << idbits) - 1), torch.full_like(best, -1)).reshape(H, W)
    fid_np = fid.numpy()
    # recompute barycentrics + depth for the winning face per pixel
    bary = np.zeros((H, W, 3), np.float32)
    depth = np.full((H, W), np.inf, np.float32)
    yy, xx = np.nonzero(fid_np >= 0)
    if len(yy):
        f = fid_np[yy, xx]
        t = tri[torch.from_numpy(f)].numpy().astype(np.float64)
        p = np.stack([xx + 0.5, yy + 0.5], 1)
        v0, v1, v2 = t[:, 0], t[:, 1], t[:, 2]
        d = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        b0 = ((v1[:, 0] - p[:, 0]) * (v2[:, 1] - p[:, 1]) - (v2[:, 0] - p[:, 0]) * (v1[:, 1] - p[:, 1])) / d
        b1 = ((v2[:, 0] - p[:, 0]) * (v0[:, 1] - p[:, 1]) - (v0[:, 0] - p[:, 0]) * (v2[:, 1] - p[:, 1])) / d
        b = np.clip(np.stack([b0, b1, 1 - b0 - b1], 1), 0, 1)
        zz = tz[torch.from_numpy(f)].numpy()
        # perspective-correct barycentrics
        bp = b / zz
        bp /= bp.sum(1, keepdims=True)
        bary[yy, xx] = bp
        depth[yy, xx] = 1.0 / (b / zz).sum(1)
    return {"face_id": fid_np, "depth": depth, "bary": bary, "R": R, "eye": e}


class Shader:
    """Per-pixel albedo from a trimesh mesh's visuals (texture / vertex / face colours)."""

    def __init__(self, mesh: trimesh.Trimesh):
        self.mesh = mesh
        self.faces = np.asarray(mesh.faces)
        self.fn = np.asarray(mesh.face_normals)
        self.mode = "flat"
        self.base = np.array([0.75, 0.75, 0.75])
        vis = mesh.visual
        if vis.kind == "texture":
            mat = vis.material
            img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
            factor = getattr(mat, "baseColorFactor", None)
            if factor is not None:
                self.base = np.asarray(factor[:3], dtype=np.float64) / (255.0 if np.max(factor) > 1 else 1.0)
            if img is not None and vis.uv is not None and len(vis.uv) == len(mesh.vertices):
                self.tex = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                self.uv = np.asarray(vis.uv, dtype=np.float64)
                self.mode = "texture"
                if factor is not None:
                    self.base = self.base  # multiplied below
            elif factor is None:
                self.base = np.array([0.75, 0.75, 0.75])
        elif vis.kind in ("vertex", "face"):
            self.fc = np.asarray(vis.face_colors[:, :3], dtype=np.float32) / 255.0
            self.mode = "face"

    def albedo(self, fid, bary):
        H, W = fid.shape
        out = np.ones((H, W, 3), np.float32)
        yy, xx = np.nonzero(fid >= 0)
        f = fid[yy, xx]
        if self.mode == "texture":
            uv = (self.uv[self.faces[f]] * bary[yy, xx][..., None]).sum(1)
            th, tw = self.tex.shape[:2]
            u = np.mod(uv[:, 0], 1.0)
            v = np.mod(uv[:, 1], 1.0)
            ti = np.clip(((1 - v) * th).astype(int), 0, th - 1)
            tj = np.clip((u * tw).astype(int), 0, tw - 1)
            out[yy, xx] = self.tex[ti, tj] * self.base
        elif self.mode == "face":
            out[yy, xx] = self.fc[f]
        else:
            out[yy, xx] = self.base
        return out

    def shade(self, r, light_dirs=None, ambient=0.35):
        fid = r["face_id"]
        alb = self.albedo(fid, r["bary"])
        yy, xx = np.nonzero(fid >= 0)
        n = self.fn[fid[yy, xx]] @ r["R"].T  # camera space normals
        n = n * np.where(n[:, 2:3] < 0, -1, 1)  # two-sided
        if light_dirs is None:
            light_dirs = [np.array([0.3, 0.5, 1.0]), np.array([-0.6, 0.2, 0.6])]
        s = np.full(len(yy), ambient)
        for L in light_dirs:
            L = L / np.linalg.norm(L)
            s += 0.55 * np.clip(n @ L, 0, 1)
        img = np.ones_like(alb)
        img[yy, xx] = np.clip(alb[yy, xx] * s[:, None], 0, 1)
        return img


def frame_object(V, n_views=4, dist_mult=2.6, fov_deg=35.0, dirs=None):
    """Eye positions around the object's bbox centre."""
    V = np.asarray(V)
    c = (V.min(0) + V.max(0)) / 2
    r = np.linalg.norm(V - c, axis=1).max()
    dist = r / math.sin(math.radians(fov_deg) / 2) * 1.05
    dirs = sphere_views(n_views) if dirs is None else np.asarray(dirs, dtype=np.float64)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return c, [c + d * dist for d in dirs]
