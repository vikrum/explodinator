"""P3-SAM automatic part segmentation of an existing mesh -> one integer label per face.

CLI:
    uv run python -m p3sam_mac.segment --mesh in.glb --out labels.npy [--device mps]
        [--prompt-num 400] [--threshold 0.95] [--point-num 100000] [--prompt-bs 16]
        [--heads fast|upstream] [--head-dtype auto|fp32|fp16|bf16]
        [--mask-select iou|finest] [--finest-min-iou 0.3]
        [--seed 42] [--post-process] [--no-fill] [--no-preview]

Face-order convention (load-bearing for downstream postprocess):
    labels[i] is the part of face i of ``trimesh.load(mesh_path, force='mesh')``
    (trimesh defaults, i.e. process=True). Internally P3-SAM runs on
    ``trimesh.Trimesh(vertices, faces, process=True)`` built from that mesh, which only
    re-merges vertices by position (so UV seams don't break face adjacency) and keeps
    the face count and order. Upstream ``clean_mesh`` (which drops/reorders faces) is
    never used. If the face count ever changed, labels are mapped back by nearest face
    centroid.

Label values: 0..K-1, contiguous, ordered by descending surface area. With
``fill_unlabeled=False`` faces P3-SAM left unassigned are -1; by default they are filled
from the nearest labelled face (centroid distance), so every face gets a label >= 0.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np

import torch
import trimesh

from . import fast_heads
from .vendor.p3sam import auto_mask as am

_UPSTREAM_GET_MASK = am.get_mask
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

_DEFAULT_CKPT = Path(__file__).resolve().parents[2] / "weights" / "p3sam" / "p3sam.safetensors"
_MODELS: dict[str, "am.P3SAM"] = {}


def _resolve_device(device: str | None) -> torch.device:
    if device in (None, "auto"):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(device)


def _ckpt_path(ckpt_path: str | None) -> str | None:
    if ckpt_path:
        return ckpt_path
    if _DEFAULT_CKPT.exists():
        return str(_DEFAULT_CKPT)
    return None  # upstream loader downloads tencent/Hunyuan3D-Part p3sam/p3sam.safetensors


def load_model(device: str | None = None, ckpt_path: str | None = None):
    dev = _resolve_device(device)
    key = str(dev)
    if key not in _MODELS:
        am.DEVICE = dev
        model = am.P3SAM()
        model.load_state_dict(_ckpt_path(ckpt_path))
        model.eval().to(dev)
        _MODELS[key] = model
    am.DEVICE = dev
    return _MODELS[key]


class _MemSampler:
    """Polls torch.mps.driver_allocated_memory() to estimate the peak."""

    def __init__(self, device: torch.device, interval=0.05):
        self.on_mps = device.type == "mps"
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._t = None

    def _poll(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())
            time.sleep(self.interval)

    def __enter__(self):
        if self.on_mps:
            self._t = threading.Thread(target=self._poll, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self._t is not None:
            self._stop.set()
            self._t.join()
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _relabel(face_ids: np.ndarray, mesh: trimesh.Trimesh, fill_unlabeled: bool) -> np.ndarray:
    face_ids = np.asarray(face_ids, dtype=np.int64)
    areas = mesh.area_faces
    valid = face_ids >= 0
    if fill_unlabeled and (~valid).any() and valid.any():
        from scipy.spatial import cKDTree

        c = mesh.triangles_center
        _, nn = cKDTree(c[valid]).query(c[~valid])
        face_ids = face_ids.copy()
        face_ids[~valid] = face_ids[valid][nn]
        valid = face_ids >= 0
    uniq = np.unique(face_ids[valid])
    part_area = np.array([areas[face_ids == u].sum() for u in uniq])
    order = uniq[np.argsort(-part_area, kind="stable")]
    lut = {int(u): i for i, u in enumerate(order)}
    out = np.full(len(face_ids), -1, dtype=np.int64)
    for u, i in lut.items():
        out[face_ids == u] = i
    return out


def _palette(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    golden = 0.61803398875
    h = (np.arange(n) * golden + rng.random()) % 1.0
    import colorsys

    cols = [colorsys.hsv_to_rgb(x, 0.65 + 0.3 * ((i * 7) % 3) / 2, 0.95) for i, x in enumerate(h)]
    return (np.array(cols) * 255).astype(np.uint8)


def write_preview(mesh: trimesh.Trimesh, labels: np.ndarray, out_base: str) -> list[str]:
    n = int(labels.max()) + 1 if len(labels) and labels.max() >= 0 else 0
    pal = _palette(max(n, 1))
    colors = np.full((len(labels), 4), 255, dtype=np.uint8)
    colors[:, :3] = 40
    ok = labels >= 0
    colors[ok, :3] = pal[labels[ok]]
    m = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)
    m.visual.face_colors = colors
    paths = [out_base + "_preview.glb", out_base + "_preview.ply"]
    m.export(paths[0])
    m.export(paths[1])
    return paths


def segment(
    mesh_path: str,
    device: str | None = None,
    prompt_num: int = 400,
    threshold: float = 0.95,
    point_num: int = 100000,
    prompt_bs: int = 16,
    seed: int = 42,
    post_process: bool = False,
    fill_unlabeled: bool = True,
    ckpt_path: str | None = None,
    heads: str = "fast",
    head_dtype: str = "auto",
    mask_select: str = "iou",
    finest_min_iou: float = 0.3,
    return_info: bool = False,
):
    """Return np.ndarray[int64] with one label per face of trimesh.load(mesh_path, force='mesh').

    With return_info=True returns (labels, info_dict) where info has timings/memory/part count.
    """
    info: dict = {"mesh_path": str(mesh_path)}
    t0 = time.time()
    dev = _resolve_device(device)
    t = time.time()
    model = load_model(str(dev), ckpt_path)
    info["t_model_load_s"] = round(time.time() - t, 3)

    t = time.time()
    orig = trimesh.load(mesh_path, force="mesh")
    work = trimesh.Trimesh(vertices=np.asarray(orig.vertices), faces=np.asarray(orig.faces), process=True)
    info["t_mesh_load_s"] = round(time.time() - t, 3)
    info.update(n_faces=int(len(orig.faces)), n_vertices=int(len(orig.vertices)),
                n_vertices_merged=int(len(work.vertices)))

    am.TIMINGS.clear()
    am.MASK_SELECT, am.FINEST_MIN_IOU = mask_select, finest_min_iou
    # prompt heads: 'fast' = exact first-layer factorisation (fast_heads.py), 'upstream' = original
    if head_dtype == "auto":
        head_dtype = "bf16" if (dev.type == "mps" and heads == "fast") else "fp32"
    am.get_mask = fast_heads.get_mask if heads == "fast" else _UPSTREAM_GET_MASK
    fast_heads.DTYPE = _DTYPES[head_dtype]
    if heads != "fast" and head_dtype != "fp32":
        raise ValueError("head_dtype only applies to heads='fast'")
    _set_seed(seed)
    if dev.type == "mps":
        torch.mps.empty_cache()
    with _MemSampler(dev) as mem:
        _aabb, face_ids, _ = am.mesh_sam(
            [model, model], work, save_path=None, point_num=point_num, prompt_num=prompt_num,
            threshold=threshold, post_process=post_process, show_info=False,
            save_mid_res=False, clean_mesh_flag=False, seed=seed, prompt_bs=prompt_bs,
        )
        if dev.type == "mps":
            torch.mps.synchronize()
    face_ids = np.asarray(face_ids)
    if len(face_ids) != len(orig.faces):  # should not happen; map back by centroid
        from scipy.spatial import cKDTree

        _, nn = cKDTree(work.triangles_center).query(orig.triangles_center)
        face_ids = face_ids[nn]
        info["face_order_remapped"] = True
    labels = _relabel(face_ids, orig, fill_unlabeled)

    stage = {k: round(v, 3) for k, v in am.TIMINGS.items()}
    named = {
        "t_features_s": stage.get("获取特征"),  # Sonata backbone + MLP
        "t_prompt_inference_s": stage.get("推理"),  # seg heads over all prompts
        "t_nms_s": stage.get("NMS"),
    }
    info["t_p3sam_total_s"] = round(sum(stage.values()), 3)
    info.update(named)
    info["stage_timings_s"] = stage
    info["t_total_s"] = round(time.time() - t0, 3)
    info["device"] = str(dev)
    info["params"] = dict(prompt_num=prompt_num, threshold=threshold, point_num=point_num,
                          prompt_bs=prompt_bs, seed=seed, post_process=post_process,
                          fill_unlabeled=fill_unlabeled, heads=heads, head_dtype=head_dtype,
                          mask_select=mask_select, finest_min_iou=finest_min_iou)
    info["n_parts"] = int(labels.max() + 1) if (labels >= 0).any() else 0
    info["n_unlabeled_faces"] = int((labels < 0).sum())
    areas = orig.area_faces
    info["part_area_frac"] = [round(float(areas[labels == i].sum() / areas.sum()), 5)
                              for i in range(info["n_parts"])]
    if dev.type == "mps":
        info["peak_mps_driver_mem_gb"] = round(mem.peak / 2**30, 2)
    info["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)  # macOS: bytes
    info["face_order"] = "trimesh.load(mesh_path, force='mesh').faces"

    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    if return_info:
        return labels, info
    return labels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True, help="output labels .npy (int64, one per face)")
    ap.add_argument("--device", default="auto", help="mps | cpu | auto")
    ap.add_argument("--prompt-num", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--point-num", type=int, default=100000)
    ap.add_argument("--prompt-bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--post-process", action="store_true", help="upstream small-part merge (uses --threshold)")
    ap.add_argument("--no-fill", action="store_true", help="leave unassigned faces as -1")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mask-select", default="iou", choices=["iou", "finest"],
                    help="iou = upstream; finest = smallest of the 3 granularity masks with IoU >= --finest-min-iou")
    ap.add_argument("--finest-min-iou", type=float, default=0.3)
    ap.add_argument("--heads", default="fast", choices=["fast", "upstream"])
    ap.add_argument("--head-dtype", default="auto", choices=["auto", *_DTYPES],
                    help="prompt-head hidden-layer dtype; auto = bf16 on mps, fp32 on cpu")
    a = ap.parse_args(argv)

    labels, info = segment(
        a.mesh, device=a.device, prompt_num=a.prompt_num, threshold=a.threshold,
        point_num=a.point_num, prompt_bs=a.prompt_bs, seed=a.seed, post_process=a.post_process,
        fill_unlabeled=not a.no_fill, ckpt_path=a.ckpt, heads=a.heads, head_dtype=a.head_dtype,
        mask_select=a.mask_select, finest_min_iou=a.finest_min_iou,
        return_info=True,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, labels)
    base = str(out.with_suffix(""))
    if not a.no_preview:
        mesh = trimesh.load(a.mesh, force="mesh")
        info["preview"] = write_preview(mesh, labels, base)
    info["labels_path"] = str(out)
    with open(base + ".json", "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: info[k] for k in ("n_parts", "t_total_s", "t_model_load_s", "t_p3sam_total_s",
                                           "device") if k in info}
                     | ({"peak_mps_driver_mem_gb": info["peak_mps_driver_mem_gb"]}
                        if "peak_mps_driver_mem_gb" in info else {})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
