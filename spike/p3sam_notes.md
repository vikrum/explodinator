# P3-SAM on Apple Silicon: spike notes (Thread B)

**Status: working.** Tencent Hunyuan3D-Part P3-SAM runs end to end on the M5 Max (MPS, and on CPU). It produces one part label per face of the input GLB. The TRELLIS glasses come out as frame front, two lenses and two temples in about 10–20 s warm on MPS, with a peak of about 12 GB.

Code: `ml/p3sam/` (a uv project, Python 3.12, torch 2.15.0). Upstream commit `e96be065` (Tencent-Hunyuan/Hunyuan3D-Part).

## How to run

```bash
cd ml/p3sam
uv sync
# weights (451 MB) go to ml/p3sam/weights/ (gitignored). If absent, they're downloaded from HF on first use.
uv run hf download tencent/Hunyuan3D-Part p3sam/p3sam.safetensors --local-dir weights   # optional

uv run python -m p3sam_mac.segment --mesh in.glb --out out/labels.npy \
    [--device mps|cpu|auto] [--prompt-num 400] [--threshold 0.95] [--point-num 100000] \
    [--prompt-bs 16] [--seed 42] [--mask-select iou|finest] [--finest-min-iou 0.3] \
    [--head-dtype auto|fp32|fp16|bf16] [--heads fast|upstream] [--post-process] [--no-fill] [--no-preview]

uv run pytest -q tests/                                   # shim + equivalence tests (15)
uv run python tools/render_labels.py in.glb out/labels.npy out/render.png   # 4-view PNG of labels
uv run python tools/batch.py OUTDIR a.glb b.glb ...       # warm in-process batch (MODES=iou,finest0.4)
uv run python tools/compare_labels.py in.glb A.npy B.npy  # area-weighted Hungarian agreement
```

Python API: `from p3sam_mac import segment; labels = segment("in.glb", device="mps")`. It returns `np.ndarray[int64]` with shape `(n_faces,)`. Pass `return_info=True` to get `(labels, info)` back. The model stays loaded across calls (one copy per device).

The CLI writes these files:
- `labels.npy`
- `labels.json`: sidecar with timings per stage, peak MPS memory, max RSS, part count, area fraction of each part and the parameters used
- `labels_preview.glb` and `labels_preview.ply`: face-coloured previews

**Recommended for glasses:** `--mask-select finest --finest-min-iou 0.4` (see Quality).

## Label and face-order convention (downstream must match)

- `labels[i]` is the part of face `i` of `trimesh.load(glb, force='mesh')`, using trimesh defaults (`process=True`).
- Internally P3-SAM runs on `trimesh.Trimesh(m.vertices, m.faces, process=True)`. This only re-merges vertices by position, so UV seams don't break face adjacency, and it keeps the face count and order (asserted; if the count ever differed, labels would be mapped back by nearest face centroid).
- Upstream `clean_mesh` (`merge_vertices` + `process(validate=True)`, which drops and reorders faces) is **never** used. The run is equivalent to upstream's `--clean_mesh 0`.
- Values are `0..K-1`, contiguous, sorted by descending surface area.
- By default, faces P3-SAM leaves unassigned (upstream -1/-2) are filled from the nearest labelled face centroid, so every label is ≥ 0. With `--no-fill` they stay -1.
- Upstream `--post_process` (merge small parts) is off by default, as the plan asks. Thread D's postprocess does the merging.

## What was ported and how

| Upstream dependency | Replacement |
|---|---|
| `spconv.pytorch` (only `SubMConv3d` k=3 in each Block's CPE, plus `SparseConvTensor`, `modules.is_spconv_module`) | `src/p3sam_mac/spconv_shim.py`: hashes voxel keys into int64 (sort + `searchsorted`), builds a neighbour map for all 27 offsets and caches it per `indice_key`, then does a chunked gather + one matmul. Injected as `sys.modules['spconv']`, `['spconv.pytorch']` and `['spconv.pytorch.modules']`. `SparseConv3d` and `SparseInverseConv3d` are stubs that raise, because Sonata never uses them. |
| `torch_scatter.segment_csr` (GridPooling) | `scatter_shim.py`: expands `indptr` into segment ids, then native `scatter_reduce_` (sum/mean/amax/amin). Works on MPS. |
| `flash_attn` | Not installed. Backbone built with `enable_flash=False`; the non-flash path uses `F.scaled_dot_product_attention` (same maths, patch size 1024). |
| `.cuda()` / `DataParallel` | `auto_mask.DEVICE` (mps/cpu), set by `segment()`. |
| `sonata.load(repo_id="facebook/sonata")` download | Not needed. `p3sam.safetensors` contains all 453 `sonata.*` tensors. The backbone is built from the vendored `sonata.json`. |
| `timm.DropPath` | Local fallback (identity at eval). |
| hard-coded `point_num=100000, prompt_num=400` inside `mesh_sam` | Now honoured from arguments. |

Every vendored file has a `NOTE (explodinator)` header listing its changes. The licence files are `ml/p3sam/LICENSE.Tencent-Hunyuan3D-Part.txt`, `NOTICE.Tencent-Hunyuan3D-Part.txt` and our own `NOTICE`.

### spconv semantics and how they were checked

- **Weight layout:** spconv 2.x KRSC, `[out, kD, kH, kW, in]`. The checkpoint confirms it: `cpe.0.weight` is `(48,3,3,3,48)` and `(512,3,3,3,512)`. The RSCK layout would put the 3s first.
- **Offset convention:** the same as `torch.nn.Conv3d` (cross-correlation): `out[p] = b + Σ_k W[:, k] · x[p + k − 1]`. Output sites are the same as input sites (submanifold).
- **Unit tests** (`tests/test_spconv_shim.py`) compare the shim with a literal numpy loop (k=3 and k=5, random 2-batch sparse sets) and with dense `F.conv3d`. They also check MPS against CPU and `segment_csr` against numpy for every reduce mode. All max abs diffs are below 1e-4.
- **End-to-end orientation check:** mean best predicted IoU over 128 prompts on the Khronos sunglasses was **0.82** as implemented, **0.54** with the kernel spatially flipped, and **0.62** with xyz transposed. The trained heads are clearly happiest with the chosen convention.
- **Upstream quirk, kept as is:** `CenterShift` in the Sonata transform modifies the sampled points in place, so the prompt heads see z-shifted coordinates. This is upstream behaviour and was not "fixed".

### Speed and memory work (beyond a literal port)

- **`fast_heads.py`:** the first Linear of each prompt head is factored as `A[point] + B[prompt] (+ mask·W)`, so the 518/777-wide matmul is never run over N×K rows.
  - Exact: matches upstream `P3SAM.forward` within 1e-4 (`tests/test_fast_heads.py`), and gives identical labels (agreement 1.0000).
  - It cuts the prompt-head stage roughly in half in fp32.
  - `--heads upstream` restores the original code path.
- **bf16 hidden layers on MPS** (the default `--head-dtype auto` means bf16 on mps, fp32 on cpu): about 2× faster again. Label agreement with full fp32 is 0.9996–0.9999.
- **`prompt_bs` default 32→16:** peak MPS memory drops from 18.6 to 11.7 GB with no speed loss.
- **MPS kernel limit:** MPS fails with "too large for kernel" once a tensor passes about 2^31 elements. 100k points × 128 prompts × 512 channels does that, so prompts are chunked internally to keep each tensor ≤ 2^30 elements.
- **`find_neighbor_part`:** upstream ran an O(P²) Python nearest-AABB loop that took about 50 s on fragmented TRELLIS meshes (thousands of floaters). It is now vectorised, takes about 2–3 s, and gives identical labels. A unit test checks it against the upstream loop, including tie-breaks.

## Timings and memory

GPU and CPU were shared with the TRELLIS thread throughout, so timings are noisy (±50%). Timings are warm (model already loaded) unless stated. Model load takes about 1 s from local safetensors.

The ablation below was run on Khronos SunglassesKhronos (13.4k faces, 100k points, 400 prompts). All runs gave 13 parts, with agreement 1.0 against the upstream-heads run.

| Config | Total | Sonata features | Prompt heads | Peak MPS driver mem |
|---|---|---|---|---|
| MPS, upstream heads, fp32, bs32 (literal port) | 56.9 s | 2.6 s | 51.6 s | **63.8 GB** |
| MPS, fast heads, fp32, bs32 | 24.7 s | – | – | 32.3 GB |
| MPS, fast heads, fp16, bs32 | 16.3 s | – | – | 18.6 GB |
| MPS, fast heads, bf16, bs32 | 11.6 s | – | – | 18.6 GB |
| **MPS, fast heads, bf16, bs16 (default)** | **10.2 s** | ~1 s | ~7–10 s | **11.7 GB** |
| CPU, fast heads, fp32, bs16 | 203 s | 1.4 s | 199 s | RSS 16.6 GB |

The same default settings on the TRELLIS glasses (≈194k faces) and other meshes:

| Run | Result |
|---|---|
| glasses_8809_512_s12, 3 warm runs in one process | 18.8 / 22.5 / 15.8 s, peak 11.6 GB. No memory growth: driver memory is 1.18 GB after each run. |
| CPU, same glasses mesh (finest0.4) | 164 s (heads 159 s), 6 parts, agreement 0.9991 with MPS |
| TRELLIS backpack (200k faces, 14.8k connected components) | 20.5 s, 25 parts, peak 16.7 GB |

Where the time goes:
- The Sonata backbone takes 0.5–3 s. The prompt heads take 7–17 s and scale with `point_num × prompt_num`, not with mesh size.
- NMS and the face-label post-processing take 2–5 s on 200k-face TRELLIS meshes.
- To trade quality for speed, reduce `--prompt-num` (e.g. 200), which roughly halves the head time. This was not quality-tested.

## Quality

Test inputs:
- Khronos SunglassesKhronos: CC-BY 4.0, in `ml/p3sam/test_assets/khronos/`.
- Khronos ChairDamaskPurplegold and Lantern.
- The TRELLIS glasses outputs: photos 8809 and 8811, at 512, 1024, 1024-cascade and s8 settings.

Renders and labels are in `ml/p3sam/outputs/` (gitignored); see `outputs/batch/montage_glasses.png`.

**Khronos sunglasses (13 parts):** very clean. It separates the two lenses, the rim, the bridge, nose pads, hinge blocks, the metal temple arms and the ear-tip sleeves. In `finest` mode the ear tips split further (15 parts).

**Chair (12) and lantern (9):** sensible. The chair gives 4 legs, seat, back and the individual rails. The lantern gives post, cap, arm, bracket, lamp and chain.

**TRELLIS glasses** (target parts: frame front, 2 lenses, 2 temples):

| Mesh | `iou` (upstream selection) | `finest`, IoU ≥ 0.4 |
|---|---|---|
| 8811_512_s12 | 6: front, 2 lenses, 2 temples, plus ear tips split off one temple ✅ | 8 (adds small slivers) |
| 8811_1024_s12 | 7: front, 2 lenses, 2 temples, plus 2 tiny bits ✅ | 7 ✅ |
| 8809_512_s12 | **3: frame and both temples as one part, plus 2 lenses** ❌ | **6: front, 2 lenses, 2 temples, plus a 1% sliver** ✅ |
| 8809_512_s12_r1 | 4 | 6 ✅ |
| 8809_1024_s12 | 10: target parts plus a few hinge/edge fragments ✅ | 11 |
| 8809_1024c_s12 | 4 (one temple merged into the front) | 8 ✅ (plus 2 near-empty specks) |
| 8809_512_s8 | 8 (noisy) | 12 (noisy; s8 meshes are rougher) |

Why `finest` helps:
- On fused TRELLIS meshes the temple is continuous with the front, so for temple prompts the IoU head prefers the coarse "whole frame" mask (IoU ≈ 0.7). The finest head still produces a clean temple mask, but with IoU ≈ 0.4.
- `--mask-select finest --finest-min-iou 0.4` picks the smallest of the 3 granularity masks whose predicted IoU is ≥ 0.4. This recovered the temples on every glasses mesh tried. Its cost is a few extra small fragments.
- Those fragments are under 1% of the area and are handled by Thread D's small-part merge.
- Recommendation: use `finest`/0.4 for the pipeline, with `iou` as the upstream-faithful fallback.

**Lenses:** segmented as their own parts in every glasses run, despite TRELLIS reconstructing them as opaque, tinted surfaces.

**Hinges and screws:** not separated on TRELLIS meshes. The geometry is too smooth at 512/1024. They do separate on the clean Khronos model.

**Determinism:** with a fixed `--seed`, repeat runs give the same labels. Sonata's `shuffle_orders` and GridSample's random pick are seeded through numpy and torch.

## Remaining issues and blockers

- **No blockers.** All CUDA-only pieces are replaced. Nothing needs compiling: the chamfer3D CUDA extension is only used by the gradio/app demos, not by `auto_mask`.
- **CPU is about 15× slower than MPS** (prompt heads in fp32). It is usable only as a fallback.
- **Licence:** the Tencent Hunyuan 3D-Part Community License excludes the EU, UK and South Korea. That is fine for this personal project and a blocker for a public launch. Sonata is Apache-2.0.
- **Not done:**
  - A quality-vs-speed sweep of `prompt_num` and `point_num`.
  - `--post-process` was not evaluated (left to Thread D).
  - Interactive point-prompt mode (upstream `app.py`) was not ported, although `fast_heads.heads_forward(model, feats, points, prompts)` already supports it in principle.
