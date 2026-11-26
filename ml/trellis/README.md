# TRELLIS.2 worker (`ml/trellis`)

Microsoft **TRELLIS.2-4B** image→textured-mesh on Apple Silicon (MPS), via
[shivampkumar/trellis-mac](https://github.com/shivampkumar/trellis-mac), wrapped in a
FastAPI server that loads the pipeline once and keeps it warm. Port **8101**.

## Setup (once)

```bash
cd ml/trellis && ./setup.sh
```

What it does (idempotent):

1. Makes sure `xcrun metal` works. If `xcode-select` points at the Command Line Tools
   (as on this Mac), it exports `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`
   for the build. If the toolchain is missing it runs `xcodebuild -downloadComponent MetalToolchain`
   (no sudo needed, ~840 MB).
2. Clones trellis-mac into `deps/trellis-mac` at pinned commit `d58628f` and applies
   `patches/pr17-cxx20.diff` (PR #17: `-std=c++20` for torch 2.15 headers + Eigen submodule init) and
   `patches/pr11-cumesh-fill-holes.diff` (PR #11: re-enable decode-time cumesh `fill_holes`).
3. Creates `ml/trellis/.venv` (uv, Python 3.11) and symlinks `deps/trellis-mac/.venv` to it.
4. Runs trellis-mac's `setup.sh`: clones TRELLIS.2, utils3d, mtlbvh, mtldiffrast, mtlmesh (cumesh),
   mtlgemm (flex_gemm), trellis2-apple (o_voxel) into `deps/trellis-mac/deps/`, builds them
   with `--no-build-isolation`, `MACOSX_DEPLOYMENT_TARGET=12.0`, and runs `patches/mps_compat.py`.
5. Installs fastapi/uvicorn and **fails if the Metal bake path isn't active**.

`requirements.lock.txt` is the resulting `uv pip freeze` (torch 2.15.0). Don't `uv sync`/`uv run`
here: the Metal packages must be built by `setup.sh` against the installed torch.

Weights (~17 GB, HF cache) download on first start: `microsoft/TRELLIS.2-4B`,
`facebook/dinov3-vitl16-pretrain-lvd1689m` (gated) and `briaai/RMBG-2.0` (gated). You need `hf auth login`.

## Run

```bash
cd ml/trellis && .venv/bin/python server.py                 # 127.0.0.1:8101, low_vram on, bf16 DiT
.venv/bin/python server.py --low-vram 0 --dit-dtype float16 # options (also env TRELLIS_LOW_VRAM / TRELLIS_DIT_DTYPE)
```

Startup returns immediately. The pipeline loads in the worker thread (~25–85 s; `/health.loaded`
turns true). A `/mesh` call made during loading waits for it.

## API

`GET /health`
```json
{"ok": true, "loaded": true, "device": "mps", "mps_allocated_gb": 0.0, "mps_driver_gb": 0.01,
 "rss_peak_gb": 17.9, "load_s": 83.4, "load_error": null, "busy": null, "jobs_done": 3,
 "low_vram": true, "dit_dtype": "bfloat16", "conv_backend": "flex_gemm", "metal_bake": true, "model": "..."}
```

`POST /mesh` (blocks until done; one job at a time, others queue)
```json
{"job_id": "abc", "image_path": "/abs/cutout.png", "out_dir": "/abs/dir",
 "seed": 42, "pipeline_type": "512", "steps": 12, "texture_size": 1024, "no_texture": false,
 "decimation_target": 200000, "alpha_mode": "OPAQUE", "save_preprocessed": true}
```
Only `job_id`, `image_path` and `out_dir` are required. `pipeline_type`: `512 | 1024 | 1024_cascade | 1536_cascade`.
`image_path` should be an RGBA cut-out. Real alpha skips RMBG. An RGB or fully opaque image goes through RMBG-2.0.
EXIF orientation is applied, and images are downscaled to 1536 px (TRELLIS crops and resizes to 1024 itself).
Response:
```json
{"job_id": "abc", "glb_path": "/abs/dir/abc.glb",
 "timings": {"load_image": 0.2, "preprocess": 0.03, "cond": 0.3, "sparse_structure": 9.4, "shape_slat": 2.2,
             "tex_slat": 1.4, "decode_shape": 2.8, "decode_tex": 0.4, "fill_holes": 0.1,
             "simplify": 0.1, "bake": 10.1, "export": 0.1},
 "total_s": 27.5, "faces": 193703, "raw_faces": 406112, "raw_vertices": 204490,
 "peak_driver_gb": 4.12, "peak_allocated_gb": 2.6, "attempts": 1, "settings": {...}}
```
It also writes `<out_dir>/<job_id>_input.png` (the cropped, premultiplied image TRELLIS actually saw) and
`<out_dir>/<job_id>.json` (the response). Errors come back as HTTP 400 (bad input), 409 (job_id already running),
500 (`{"detail": "..."}`) or 503 (load failed).

`GET /progress/{job_id}`
```json
{"job_id": "abc", "stage": "shape_slat", "stage_index": 4, "stage_count": 12, "elapsed_s": 21.3,
 "done": false, "error": null, "step": 7, "steps": 12, "attempt": 1}
```
Stages, in order: `load_image, preprocess, cond, sparse_structure, shape_slat, tex_slat, decode_shape,
decode_tex, fill_holes, simplify, bake, export`. With `no_texture` the stages are
`load_image, preprocess, cond, sparse_structure, shape_slat, decode_shape, fill_holes, simplify, export`; `tex_slat` is
still sampled because `pipeline.run` always does it, and its time gets folded in. When finished: `stage: "done"`,
`stage_index == stage_count`, `done: true`. On failure: `done: true, error: "..."`.

## Behaviour and guards

- Stage timing works by wrapping the pipeline's methods (`preprocess_image`, `get_cond`, `sample_*`, `decode_*`)
  plus `Mesh.fill_holes`, with `torch.mps.synchronize()` at each stage end. Sampler steps are counted
  through `sampler.sample_once`.
- Empty mesh (GPU watchdog, trellis-mac issue #8): it retries once (`attempts: 2`), then returns a 500.
- Texture bake always uses the Metal stack (`o_voxel.postprocess.to_glb` + mtldiffrast + cumesh + flex_gemm).
  If that stack isn't importable, the server refuses to load. It never falls back to the hours-long
  CPU xatlas/KDTree baker.
- The mesh is pre-simplified to 200K faces (`fast_simplification`) before the bake, as `generate.py` does.
  GLB output is Y-up glTF, roughly unit-sized and centred.
- After every request it runs `gc.collect(); torch.mps.empty_cache()`. MPS memory goes back to about 0 between jobs.

## Tools

- `bench.py`: client that POSTs `/mesh`, prints `/progress`, and appends to `outputs/bench.jsonl`.
- `preview.py out.glb`: mesh stats (components, boundary edges) plus a 2×2 textured offscreen render (`*_preview.png`).

Benchmarks and findings are in `spike/trellis_bench.md`.
