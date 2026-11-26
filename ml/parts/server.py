"""Parts server (FastAPI, 127.0.0.1:8102): SAM 2.1 click segmentation + cut-out,
mesh part segmentation (PartField / P3-SAM subprocess / SAMesh fallback), and
labels -> exploded-view parts GLB.

Run:  cd ml/parts && uv run uvicorn server:app --host 127.0.0.1 --port 8102
  or: cd ml/parts && uv run python server.py

Env: PARTS_DEVICE=mps|cpu (default mps if available), SAM2_MODEL (default
facebook/sam2.1-hiera-large), PARTS_PRELOAD_SAM=0 to load SAM lazily.

Conventions
- Image coordinates (clicks, masks, bbox) are in the EXIF-transposed display
  orientation of the source photo, full resolution, origin top-left.
- labels.npy: int32, one label per face of trimesh.load(glb_path, force='mesh')
  (multi-primitive GLBs: primitives concatenated in scene.graph.nodes_geometry order
  with transforms baked == trimesh.util.concatenate(scene.dump())). See postprocess.py.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import threading
import time
import traceback

import numpy as np
import torch  # noqa: F401  (import before pymeshlab, see postprocess.py)
import trimesh
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import postprocess
import sam_engine

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
P3SAM_DIR = os.path.join(REPO, "ml", "p3sam")
P3SAM_PY = os.path.join(P3SAM_DIR, ".venv", "bin", "python")

DEVICE = sam_engine.pick_device()
GPU_LOCK = threading.Lock()  # one GPU-heavy job at a time
_state: dict = {"sam": None, "partfield": None, "sam_error": None, "partfield_error": None}
_load_lock = threading.Lock()

app = FastAPI(title="explodinator parts", version="0.1")


def _mps_gb():
    try:
        if DEVICE.type == "mps":
            return round(torch.mps.driver_allocated_memory() / 1e9, 3)
    except Exception:
        pass
    return None


def _cleanup():
    gc.collect()
    if DEVICE.type == "mps":
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def get_sam() -> sam_engine.SamEngine:
    with _load_lock:
        if _state["sam"] is None:
            try:
                _state["sam"] = sam_engine.SamEngine(device=DEVICE)
            except Exception as e:  # pragma: no cover
                _state["sam_error"] = repr(e)
                raise
        return _state["sam"]


def get_partfield():
    with _load_lock:
        if _state["partfield"] is None:
            from partfield_seg import PartFieldSegmenter
            try:
                _state["partfield"] = PartFieldSegmenter(DEVICE)
            except Exception as e:  # pragma: no cover
                _state["partfield_error"] = repr(e)
                raise
        return _state["partfield"]


def p3sam_available() -> bool:
    return os.path.exists(P3SAM_PY) and os.path.exists(os.path.join(P3SAM_DIR, "src", "p3sam_mac", "segment.py"))


@app.middleware("http")
async def _after(request: Request, call_next):
    try:
        return await call_next(request)
    finally:
        _cleanup()


@app.on_event("startup")
def _startup():
    if os.environ.get("PARTS_PRELOAD_SAM", "1") != "0":
        threading.Thread(target=lambda: _safe(get_sam), daemon=True).start()


def _safe(fn):
    try:
        fn()
    except Exception:
        traceback.print_exc()


# --------------------------------------------------------------------- health
@app.get("/health")
def health():
    methods = ["samesh", "partfield"]
    if p3sam_available():
        methods.append("p3sam")
    return {
        "ok": True,
        "device": str(DEVICE),
        "methods_available": methods,
        "mps_driver_gb": _mps_gb(),
        "sam_loaded": _state["sam"] is not None,
        "sam_model": sam_engine.MODEL_ID,
        "partfield_loaded": _state["partfield"] is not None,
        "errors": {k: v for k, v in _state.items() if k.endswith("_error") and v},
    }


# ------------------------------------------------------------------------ SAM
class EmbedReq(BaseModel):
    image_path: str


@app.post("/sam/embed")
def sam_embed(req: EmbedReq):
    if not os.path.exists(req.image_path):
        raise HTTPException(404, f"image not found: {req.image_path}")
    sam = get_sam()
    with GPU_LOCK:
        return sam.embed(req.image_path)


class ClickReq(BaseModel):
    image_id: str
    points: list[list[float]]  # [[x, y, label(1 fg | 0 bg)], ...] display px
    out_path: str


@app.post("/sam/click")
def sam_click(req: ClickReq):
    if not req.points:
        raise HTTPException(400, "points is empty")
    sam = get_sam()
    try:
        with GPU_LOCK:
            return sam.click(req.image_id, req.points, req.out_path)
    except KeyError as e:
        raise HTTPException(404, str(e))


class CutoutReq(BaseModel):
    image_path: str
    mask_path: str
    out_path: str
    fill_holes: bool = False  # fill every enclosed hole (can close temple/frame gaps)
    fill_lens_holes: bool = True  # fill only compact convex holes (clear lenses)
    crop: bool = True
    feather_px: float = 1.5


@app.post("/cutout")
def cutout(req: CutoutReq):
    for p in (req.image_path, req.mask_path):
        if not os.path.exists(p):
            raise HTTPException(404, f"not found: {p}")
    try:
        return sam_engine.cutout(req.image_path, req.mask_path, req.out_path, feather_px=req.feather_px,
                                 fill_holes=req.fill_holes, crop=req.crop,
                                 fill_lens_holes=req.fill_lens_holes)
    except ValueError as e:
        raise HTTPException(400, str(e))


# -------------------------------------------------------------------- segment
class SegmentReq(BaseModel):
    glb_path: str
    method: str = "p3sam"  # partfield | p3sam | samesh
    k: int | None = None
    out_dir: str
    n_views: int = 16  # samesh only
    timeout_s: int = 900  # p3sam only
    # p3sam only: "finest" recovers thin parts (e.g. glasses temples) that "iou" merges
    # into the frame; slivers it adds are absorbed by /parts min_area_frac merge.
    mask_select: str = "finest"
    finest_min_iou: float = 0.4


def _run_p3sam(glb, out_path, timeout_s, mask_select="finest", finest_min_iou=0.4):
    if not p3sam_available():
        raise HTTPException(503, f"p3sam unavailable: expected {P3SAM_PY} and {P3SAM_DIR}/src/p3sam_mac/segment.py")
    cmd = [P3SAM_PY, "-m", "p3sam_mac.segment", "--mesh", glb, "--out", out_path, "--no-preview",
           "--mask-select", mask_select]
    if mask_select == "finest":
        cmd += ["--finest-min-iou", str(finest_min_iou)]
    try:
        r = subprocess.run(cmd, cwd=P3SAM_DIR, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, f"p3sam timed out after {timeout_s}s")
    if r.returncode != 0 or not os.path.exists(out_path):
        tail = (r.stderr or r.stdout or "")[-2000:]
        raise HTTPException(500, f"p3sam failed (exit {r.returncode}): {tail}")
    return np.load(out_path).astype(np.int64), r.stdout[-1000:]


@app.post("/segment")
def segment(req: SegmentReq):
    if not os.path.exists(req.glb_path):
        raise HTTPException(404, f"glb not found: {req.glb_path}")
    os.makedirs(req.out_dir, exist_ok=True)
    t0 = time.time()
    mesh = trimesh.load(req.glb_path, force="mesh")
    timings = {"load_s": round(time.time() - t0, 3)}
    extra: dict = {}
    labels_path = os.path.join(req.out_dir, "labels.npy")
    with GPU_LOCK:
        t1 = time.time()
        if req.method == "partfield":
            seg = get_partfield()
            labels, tm, extra = seg.segment(mesh, k=req.k or 8, out_dir=req.out_dir)
            timings.update(tm)
        elif req.method == "samesh":
            import samesh_seg
            labels, tm, extra = samesh_seg.segment(mesh, get_sam(), n_views=req.n_views, k=req.k,
                                                   out_dir=req.out_dir)
            timings.update(tm)
        elif req.method == "p3sam":
            labels, log = _run_p3sam(os.path.abspath(req.glb_path), labels_path, req.timeout_s,
                                     req.mask_select, req.finest_min_iou)
            if req.k is not None and labels.max() + 1 > req.k:
                import samesh_seg
                labels = samesh_seg.merge_to_k(mesh, np.maximum(labels, 0), req.k)
            extra["log_tail"] = log
        else:
            raise HTTPException(400, f"unknown method {req.method!r} (partfield|p3sam|samesh)")
        timings["segment_s"] = round(time.time() - t1, 3)
    labels = np.asarray(labels).reshape(-1)
    if len(labels) != len(mesh.faces):
        raise HTTPException(500, f"label count {len(labels)} != face count {len(mesh.faces)}")
    np.save(labels_path, labels.astype(np.int32))
    timings["total_s"] = round(time.time() - t0, 3)
    n_parts = int(len(np.unique(labels[labels >= 0])))
    meta = {"labels_path": labels_path, "n_parts": n_parts, "timings": timings, "method": req.method,
            "k": req.k, "face_count": int(len(mesh.faces)),
            "face_order": "trimesh.load(glb_path, force='mesh').faces",
            **{k: v for k, v in extra.items() if k in ("labels_by_k", "n_components", "n_regions",
                                                        "n_communities", "unseen_faces")}}
    with open(os.path.join(req.out_dir, f"segment_{req.method}.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return meta


# ---------------------------------------------------------------------- parts
class PartsReq(BaseModel):
    glb_path: str
    labels_path: str
    out_dir: str
    min_area_frac: float = 0.005
    cap: bool = True


@app.post("/parts")
def parts(req: PartsReq):
    for p in (req.glb_path, req.labels_path):
        if not os.path.exists(p):
            raise HTTPException(404, f"not found: {p}")
    t0 = time.time()
    try:
        with GPU_LOCK:
            res = postprocess.build_parts(req.glb_path, np.load(req.labels_path), req.out_dir,
                                          min_area_frac=req.min_area_frac, cap=req.cap)
    except ValueError as e:
        raise HTTPException(400, str(e))
    res["timings"] = {"total_s": round(time.time() - t0, 3)}
    return res


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8102)
