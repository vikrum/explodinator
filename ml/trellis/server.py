"""
TRELLIS.2-4B image-to-3D worker for explodinator (FastAPI, 127.0.0.1:8101).

Loads the trellis-mac-patched TRELLIS.2 pipeline once on MPS and keeps it
warm. One generation at a time (single worker thread + lock).

    cd ml/trellis && .venv/bin/python server.py [--low-vram 1|0] [--dit-dtype bfloat16|float16]

Endpoints
    GET  /health              -> {ok, loaded, device, mps_allocated_gb, mps_driver_gb, ...}
    POST /mesh                -> {glb_path, timings, total_s, faces, peak_driver_gb, ...}
    GET  /progress/{job_id}   -> {stage, stage_index, stage_count, elapsed_s, done, error, ...}
"""

import os
import sys

# --- Environment: MUST be set before torch is imported anywhere -------------
# (copied from trellis-mac/generate.py)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
try:
    import flex_gemm  # noqa: F401  (mtlgemm; MSL 4.0 metallib, macOS 26+)
    os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
except (ImportError, RuntimeError):
    os.environ.setdefault("SPARSE_CONV_BACKEND", "none")

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, "deps", "trellis-mac")
sys.path.insert(0, os.path.join(TM, "TRELLIS.2"))
sys.path.append(os.path.join(TM, "stubs"))

import argparse
import gc
import json
import resource
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageOps
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import asyncio
import uvicorn

GB = 1024 ** 3
MODEL_ID = os.environ.get("TRELLIS_MODEL", "microsoft/TRELLIS.2-4B")

STAGES_TEXTURED = [
    "load_image", "preprocess", "cond", "sparse_structure", "shape_slat",
    "tex_slat", "decode_shape", "decode_tex", "fill_holes", "simplify", "bake", "export",
]
STAGES_UNTEXTURED = [s for s in STAGES_TEXTURED if s not in ("tex_slat", "decode_tex", "bake")]

WATCHDOG_SIGNATURES = ("non-zero size", "BVH needs at least 8 triangles")


class EmptyMeshError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State:
    pipeline = None
    loaded = False
    load_error: Optional[str] = None
    load_s: Optional[float] = None
    low_vram = True
    dit_dtype = "bfloat16"
    conv_backend = os.environ["SPARSE_CONV_BACKEND"]
    metal_bake_ok = False
    lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trellis")
    progress: dict = {}          # job_id -> dict
    current_job: Optional[str] = None
    jobs_done = 0


S = State()


def mps_mem():
    if not torch.backends.mps.is_available():
        return 0.0, 0.0
    return (torch.mps.current_allocated_memory() / GB, torch.mps.driver_allocated_memory() / GB)


def rss_peak_gb():
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB


class PeakSampler:
    """Polls MPS driver memory in a background thread to estimate the peak."""

    def __init__(self, interval=0.2):
        self.interval = interval
        self.peak_driver = 0.0
        self.peak_alloc = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def sample(self):
        a, d = mps_mem()
        self.peak_alloc = max(self.peak_alloc, a)
        self.peak_driver = max(self.peak_driver, d)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.sample()


# ---------------------------------------------------------------------------
# Stage instrumentation
# ---------------------------------------------------------------------------
class JobTracker:
    def __init__(self, job_id: str, stages: list):
        self.job_id = job_id
        self.stages = stages
        self.timings: dict = {}
        self.t0 = time.time()
        self.prog = {
            "job_id": job_id, "stage": "queued", "stage_index": 0, "stage_count": len(stages),
            "elapsed_s": 0.0, "done": False, "error": None, "step": None, "steps": None,
            "attempt": 1, "started_at": self.t0,
        }
        S.progress[job_id] = self.prog

    def enter(self, stage: str):
        self.prog["stage"] = stage
        if stage in self.stages:
            self.prog["stage_index"] = self.stages.index(stage)
        self.prog["step"] = None
        self.prog["steps"] = None
        self.prog["elapsed_s"] = round(time.time() - self.t0, 2)

    def add(self, stage: str, dt: float):
        self.timings[stage] = round(self.timings.get(stage, 0.0) + dt, 3)
        self.prog["elapsed_s"] = round(time.time() - self.t0, 2)

    def timed(self, stage: str):
        tracker = self

        class _Ctx:
            def __enter__(self_):
                tracker.enter(stage)
                self_.t = time.time()

            def __exit__(self_, *exc):
                if torch.backends.mps.is_available():
                    torch.mps.synchronize()
                tracker.add(stage, time.time() - self_.t)

        return _Ctx()


_TLS = threading.local()


def _tracker() -> Optional[JobTracker]:
    return getattr(_TLS, "tracker", None)


def instrument(pipeline):
    """Wrap the pipeline's stage methods (instance attributes) to record timing
    and current stage for the active job. Also hooks sampler steps."""

    def wrap(name, stage):
        orig = getattr(pipeline, name)

        def wrapped(*a, **kw):
            tr = _tracker()
            if tr is None:
                return orig(*a, **kw)
            with tr.timed(stage):
                return orig(*a, **kw)

        setattr(pipeline, name, wrapped)

    wrap("preprocess_image", "preprocess")
    wrap("get_cond", "cond")
    wrap("sample_sparse_structure", "sparse_structure")
    wrap("sample_shape_slat", "shape_slat")
    wrap("sample_shape_slat_cascade", "shape_slat")
    wrap("sample_tex_slat", "tex_slat")
    wrap("decode_shape_slat", "decode_shape")
    wrap("decode_tex_slat", "decode_tex")

    # decode-time hole fill (re-enabled by PR #11) lives on the Mesh class
    from trellis2.representations.mesh import base as mesh_base
    if not getattr(mesh_base.Mesh.fill_holes, "_wrapped", False):
        orig_fh = mesh_base.Mesh.fill_holes

        def fill_holes(self, *a, **kw):
            tr = _tracker()
            if tr is None:
                return orig_fh(self, *a, **kw)
            with tr.timed("fill_holes"):
                return orig_fh(self, *a, **kw)

        fill_holes._wrapped = True
        mesh_base.Mesh.fill_holes = fill_holes

    # Sampler step counter for progress
    for attr in ("sparse_structure_sampler", "shape_slat_sampler", "tex_slat_sampler"):
        sampler = getattr(pipeline, attr)
        orig_sample = sampler.sample
        orig_once = sampler.sample_once

        def sample(*a, _orig=orig_sample, **kw):
            tr = _tracker()
            if tr is not None:
                tr.prog["steps"] = kw.get("steps")
                tr.prog["step"] = 0
            return _orig(*a, **kw)

        def sample_once(*a, _orig=orig_once, **kw):
            out = _orig(*a, **kw)
            tr = _tracker()
            if tr is not None and tr.prog.get("step") is not None:
                tr.prog["step"] += 1
                tr.prog["elapsed_s"] = round(time.time() - tr.t0, 2)
            return out

        sampler.sample = sample
        sampler.sample_once = sample_once


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def check_metal_bake():
    import o_voxel.postprocess as pp
    ok = (getattr(pp, "_BACKEND", None) == "metal" and getattr(pp, "_HAS_DR", False)
          and getattr(pp, "_HAS_GPU_DEPS", False))
    if ok and not getattr(pp, "_HAS_FLEX_GEMM", False):
        # Same fix generate.py applies when flex_gemm's grid_sample is missing.
        import torch.nn.functional as F

        def _gs3d_fix(feats, coords, shape, grid, mode="trilinear"):
            B, C, D, H, W = shape[0], shape[1], shape[2], shape[3], shape[4]
            dense = torch.zeros(B, C, D, H, W, dtype=feats.dtype, device=feats.device)
            b = coords[:, 0].long()
            dense[b, :, coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()] = feats
            g = torch.stack([grid[..., 2] / (W - 1) * 2 - 1, grid[..., 1] / (H - 1) * 2 - 1,
                             grid[..., 0] / (D - 1) * 2 - 1], dim=-1).reshape(B, 1, 1, -1, 3)
            s = F.grid_sample(dense, g, mode="bilinear", align_corners=True, padding_mode="border")
            M = grid.shape[1]
            return s.reshape(B, C, M).permute(0, 2, 1).reshape(B * M, C)

        pp._grid_sample_3d = _gs3d_fix
    return ok, {"backend": getattr(pp, "_BACKEND", None), "mtldiffrast": getattr(pp, "_HAS_DR", False),
                "cumesh": getattr(pp, "_HAS_MESH", False), "flex_gemm": getattr(pp, "_HAS_FLEX_GEMM", False)}


def set_dit_dtype(pipeline, name):
    """PR #12: optionally recast the flow DiTs (default bf16) to fp16."""
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if dt is torch.bfloat16:
        return
    for k in ("sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024",
              "tex_slat_flow_model_512", "tex_slat_flow_model_1024"):
        m = pipeline.models.get(k)
        if m is None:
            continue
        if callable(getattr(m, "convert_to", None)):
            m.convert_to(dt)
        else:
            m.to(dt)
            if hasattr(m, "dtype"):
                m.dtype = dt


def load_pipeline():
    try:
        ok, info = check_metal_bake()
        S.metal_bake_ok = ok
        print(f"[trellis] Metal bake stack: {info}", flush=True)
        if not ok:
            raise RuntimeError(f"Metal bake path unavailable ({info}); refusing to use the hours-long CPU baker. "
                               "Re-run ml/trellis/setup.sh.")
        t0 = time.time()
        from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
        p = Trellis2ImageTo3DPipeline.from_pretrained(MODEL_ID)
        p.low_vram = S.low_vram
        set_dit_dtype(p, S.dit_dtype)
        p.to(torch.device("mps"))
        instrument(p)
        S.pipeline = p
        S.load_s = round(time.time() - t0, 1)
        S.loaded = True
        gc.collect()
        torch.mps.empty_cache()
        a, d = mps_mem()
        print(f"[trellis] loaded in {S.load_s}s low_vram={S.low_vram} dit={S.dit_dtype} "
              f"conv={S.conv_backend} mps_alloc={a:.1f}GB driver={d:.1f}GB", flush=True)
    except Exception as e:
        S.load_error = f"{type(e).__name__}: {e}"
        traceback.print_exc()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
class MeshRequest(BaseModel):
    job_id: str
    image_path: str
    out_dir: str
    seed: int = 42
    pipeline_type: str = "512"          # 512 | 1024 | 1024_cascade
    steps: Optional[int] = 12           # None -> pipeline.json defaults
    texture_size: int = 1024
    no_texture: bool = False
    decimation_target: int = 200000     # pre-simplify target (mtlbvh crashes on huge meshes)
    alpha_mode: str = "OPAQUE"          # OPAQUE | auto | BLEND | MASK (auto lets clear lenses go see-through)
    save_preprocessed: bool = True      # writes <out_dir>/<job_id>_input.png (what TRELLIS saw)


def _load_image(path: str) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
    # Big photos: downscale long edge to 1536 before RMBG (preprocess resizes to 1024 anyway).
    if max(img.size) > 1536:
        s = 1536 / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    return img


def _run_pipeline(p, pre, req: MeshRequest, tr: JobTracker):
    sp = {"steps": req.steps} if req.steps else {}
    try:
        outputs = p.run(pre, seed=req.seed, pipeline_type=req.pipeline_type,
                        sparse_structure_sampler_params=sp, shape_slat_sampler_params=sp,
                        tex_slat_sampler_params=sp, preprocess_image=False)
    except (IndexError, AssertionError) as e:
        if any(sig in str(e) for sig in WATCHDOG_SIGNATURES):
            raise EmptyMeshError(f"decoder produced empty mesh (GPU watchdog?): {e}") from e
        raise
    m = outputs[0] if isinstance(outputs, list) else outputs
    if m.vertices.shape[0] == 0 or m.faces.shape[0] == 0:
        raise EmptyMeshError("decoder produced empty mesh (GPU watchdog?)")
    return m


def _export(m, req: MeshRequest, tr: JobTracker) -> tuple:
    import trimesh
    glb_path = os.path.join(req.out_dir, f"{req.job_id}.glb")
    verts_np = m.vertices.detach().cpu().numpy()
    faces_np = m.faces.detach().cpu().numpy()
    raw_faces = int(faces_np.shape[0])

    with tr.timed("simplify"):
        target = min(req.decimation_target, len(faces_np))
        if len(faces_np) > target:
            import fast_simplification
            sv, sf = fast_simplification.simplify(verts_np, faces_np, 1.0 - target / len(faces_np))
            sv_t = torch.from_numpy(sv).float()
            sf_t = torch.from_numpy(sf.astype("int32"))
        else:
            sv_t, sf_t = m.vertices.detach().cpu().float(), m.faces.detach().cpu().int()

    if req.no_texture:
        with tr.timed("export"):
            v = sv_t.numpy().copy()
            v[:, 1], v[:, 2] = v[:, 2].copy(), -v[:, 1].copy()   # match to_glb axis convention
            tm = trimesh.Trimesh(vertices=v, faces=sf_t.numpy(), process=False)
            tm.export(glb_path)
        return glb_path, int(tm.faces.shape[0]), raw_faces

    if not S.metal_bake_ok:
        raise RuntimeError("Metal bake path unavailable; refusing CPU baker")
    import o_voxel.postprocess
    with tr.timed("bake"):
        glb = o_voxel.postprocess.to_glb(
            vertices=sv_t, faces=sf_t,
            attr_volume=m.attrs.detach().cpu(), coords=m.coords.detach().cpu(),
            attr_layout=m.layout, voxel_size=m.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=target, texture_size=req.texture_size,
            alpha_mode=req.alpha_mode, verbose=True,
        )
    with tr.timed("export"):
        glb.export(glb_path)
    return glb_path, int(glb.faces.shape[0]), raw_faces


def generate(req: MeshRequest) -> dict:
    p = S.pipeline
    stages = STAGES_UNTEXTURED if req.no_texture else STAGES_TEXTURED
    tr = JobTracker(req.job_id, stages)
    _TLS.tracker = tr
    S.current_job = req.job_id
    a0, d0 = mps_mem()
    try:
        os.makedirs(req.out_dir, exist_ok=True)
        with PeakSampler() as ps:
            with tr.timed("load_image"):
                img = _load_image(req.image_path)
            pre = p.preprocess_image(img)   # RMBG unless real alpha; crop + premultiply (timed by wrapper)
            if req.save_preprocessed:
                pre.save(os.path.join(req.out_dir, f"{req.job_id}_input.png"))
            attempts = 0
            while True:
                attempts += 1
                tr.prog["attempt"] = attempts
                try:
                    m = _run_pipeline(p, pre, req, tr)
                    break
                except EmptyMeshError as e:
                    print(f"[trellis] {req.job_id}: {e}; attempt {attempts}", flush=True)
                    gc.collect()
                    torch.mps.empty_cache()
                    if attempts >= 2:
                        raise
            n_verts = int(m.vertices.shape[0])
            glb_path, faces, raw_faces = _export(m, req, tr)
            del m
        total = round(time.time() - tr.t0, 2)
        res = {
            "job_id": req.job_id,
            "glb_path": os.path.abspath(glb_path),
            "timings": tr.timings,
            "total_s": total,
            "faces": faces,
            "raw_faces": raw_faces,
            "raw_vertices": n_verts,
            "peak_driver_gb": round(ps.peak_driver, 2),
            "peak_allocated_gb": round(ps.peak_alloc, 2),
            "attempts": attempts,
            "settings": {"pipeline_type": req.pipeline_type, "steps": req.steps, "seed": req.seed,
                         "texture_size": req.texture_size, "low_vram": S.low_vram, "dit_dtype": S.dit_dtype,
                         "conv_backend": S.conv_backend, "no_texture": req.no_texture},
        }
        tr.prog.update(stage="done", stage_index=len(stages), done=True, elapsed_s=total, result=res)
        with open(os.path.join(req.out_dir, f"{req.job_id}.json"), "w") as f:
            json.dump(res, f, indent=2)
        return res
    except Exception as e:
        traceback.print_exc()
        tr.prog.update(done=True, error=f"{type(e).__name__}: {e}", elapsed_s=round(time.time() - tr.t0, 2))
        raise
    finally:
        _TLS.tracker = None
        S.current_job = None
        S.jobs_done += 1
        gc.collect()
        torch.mps.empty_cache()
        a1, d1 = mps_mem()
        tr.prog["mem_after"] = {"mps_allocated_gb": round(a1, 2), "mps_driver_gb": round(d1, 2)}
        print(f"[trellis] {req.job_id}: mem before alloc={a0:.2f} driver={d0:.2f} "
              f"after alloc={a1:.2f} driver={d1:.2f} GB", flush=True)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    S.executor.submit(load_pipeline)   # load in the worker thread; /health answers meanwhile
    yield
    S.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="explodinator TRELLIS.2 worker", lifespan=lifespan)


@app.get("/health")
def health():
    a, d = mps_mem()
    return {
        "ok": S.load_error is None,
        "loaded": S.loaded,
        "device": "mps" if torch.backends.mps.is_available() else "cpu",
        "mps_allocated_gb": round(a, 2),
        "mps_driver_gb": round(d, 2),
        "rss_peak_gb": round(rss_peak_gb(), 2),
        "load_s": S.load_s,
        "load_error": S.load_error,
        "busy": S.current_job,
        "jobs_done": S.jobs_done,
        "low_vram": S.low_vram,
        "dit_dtype": S.dit_dtype,
        "conv_backend": S.conv_backend,
        "metal_bake": S.metal_bake_ok,
        "model": MODEL_ID,
    }


@app.post("/mesh")
async def mesh(req: MeshRequest):
    if S.load_error:
        raise HTTPException(503, f"pipeline failed to load: {S.load_error}")
    if not os.path.exists(req.image_path):
        raise HTTPException(400, f"image_path not found: {req.image_path}")
    if req.pipeline_type not in ("512", "1024", "1024_cascade", "1536_cascade"):
        raise HTTPException(400, f"bad pipeline_type {req.pipeline_type}")
    if req.job_id in S.progress and not S.progress[req.job_id].get("done"):
        raise HTTPException(409, f"job {req.job_id} already running")
    S.progress[req.job_id] = {"job_id": req.job_id, "stage": "queued", "stage_index": 0,
                              "stage_count": len(STAGES_UNTEXTURED if req.no_texture else STAGES_TEXTURED),
                              "elapsed_s": 0.0, "done": False, "error": None}

    def work():
        while not S.loaded:            # queued behind startup load
            if S.load_error:
                raise RuntimeError(S.load_error)
            time.sleep(0.5)
        with S.lock:
            return generate(req)

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(S.executor, work)
    except Exception as e:
        raise HTTPException(500, f"{type(e).__name__}: {e}")


@app.get("/progress/{job_id}")
def progress(job_id: str):
    pr = S.progress.get(job_id)
    if pr is None:
        raise HTTPException(404, f"unknown job {job_id}")
    out = {k: v for k, v in pr.items() if k != "result"}
    if not pr.get("done") and "started_at" in pr:
        out["elapsed_s"] = round(time.time() - pr["started_at"], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("TRELLIS_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("TRELLIS_PORT", "8101")))
    ap.add_argument("--low-vram", type=int, choices=[0, 1], default=int(os.environ.get("TRELLIS_LOW_VRAM", "1")),
                    help="1 = models shuttle CPU<->MPS per stage (pipeline default); 0 = all resident on MPS")
    ap.add_argument("--dit-dtype", default=os.environ.get("TRELLIS_DIT_DTYPE", "bfloat16"),
                    choices=["bfloat16", "float16", "float32"], help="flow DiT compute dtype (PR #12)")
    args = ap.parse_args()
    S.low_vram = bool(args.low_vram)
    S.dit_dtype = args.dit_dtype
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
