# TRELLIS.2-4B on the M5 Max: benchmark (Thread A)

Date: 2026-11-25. Machine: Apple M5 Max (40-core GPU), 128 GB, macOS 26.6.
Stack: trellis-mac `d58628f` + PR #17 (c++20) + PR #11 (cumesh fill_holes), torch 2.15.0, Python 3.11.
Worker: `ml/trellis/server.py` (FastAPI :8101), driven by `ml/trellis/bench.py`. Raw data: `ml/trellis/outputs/bench.jsonl`.
Every GLB has a `*_preview.png` (2×2 textured render) beside it, made by `ml/trellis/preview.py`.

**Noise warning.** Other spike agents (P3-SAM, parts) shared the GPU for most of these runs. Rows marked
**clean** were measured at the end, when nothing else was using the GPU (checked with `ps`). Treat the other
rows as upper bounds; runs of the same config vary by ±30%.

## Headline

- **Mesh step on the M5: about 28–35 s at 512/12 steps, about 50–57 s at 1024/12 steps.** That's warm,
  textured, with the Metal bake included. The PRD figure for trellis-mac on an M4 Pro is 3 min 20 s.
- **Model load: 66–83 s** at server start, once. After that the pipeline stays warm.
- **Memory:** with `low_vram=True` (default), MPS driver memory peaks around 4.1 GB at 512 and 5.2 GB at 1024,
  and goes back to about 0 after each job. Process RSS peaks at 19.4 GB, because the models are parked in CPU RAM,
  which is unified memory anyway. With `low_vram=False`, 16.8 GB stays resident on MPS (peak 17–19 GB)
  and it is **not faster**, so keep `low_vram=True`.
- **No memory growth.** Three consecutive runs (r1–r3) in each mode left driver memory at 0.01 GB
  (lv1) or 16.80 GB (lv0) after every job. The same holds across all 30 jobs on one server.
- The GPU watchdog empty-mesh problem (issue #8) never happened in about 30 runs. The retry-once guard is in place anyway.
- The Metal bake path (o_voxel + mtldiffrast + cumesh + flex_gemm) is active in every run: bake takes 7–17 s.
  The server refuses to start if that stack is missing.

## Clean runs (GPU otherwise idle, low_vram=True, bf16, flex_gemm, texture 1024)

| input | pipeline/steps | total s | cond | sparse struct | shape SLat | tex SLat | decode shape | decode tex | fill_holes | simplify | bake | raw faces | GLB faces | peak MPS driver GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cutout_8809 | 512 / 12 | **28.3** | 0.3 | 9.0 | 2.2 | 1.4 | 2.8 | 0.4 | 0.1 | 0.1 | 11.3 | 406K | 194K | 4.12 |
| cutout_8811 | 512 / 12 | **34.6** | 0.4 | 9.4 | 2.6 | 1.6 | 4.1 | 0.4 | 0.1 | 0.1 | 15.0 | 608K | 200K | 4.11 |
| cutout_8809 | 512 / 8 | **21.8** | 0.3 | 6.4 | 1.7 | 1.0 | 3.4 | 0.4 | 0.1 | 0.1 | 7.4 | 500K | 194K | 4.12 |
| cutout_8809 | 1024 / 12 | **49.0** | 0.9 | 9.4 | 9.3 | 5.5 | 10.5 | 0.9 | 0.3 | 0.4 | 9.2 | 1.56M | 192K | 5.16 |
| cutout_8811 | 1024 / 12 | **56.7** | 0.9 | 9.1 | 10.9 | 6.5 | 15.4 | 1.1 | 0.4 | 0.7 | 7.9 | 2.37M | 196K | 5.20 |
| cutout_8811 | 512 / 12, `no_texture` | **19.2** | 0.4 | 9.0 | 2.6 | 1.6* | 4.0 | 0.4* | 0.1 | 0.1 | — | 608K | 200K | 4.07 |

\* `pipeline.run` always samples and decodes the texture latent, so `no_texture` only skips the bake.

Load time (`from_pretrained` plus `.to(mps)`): 83 s cold (first start after download), 66–78 s on later starts.

## All runs (mostly contended)

| job | config | total s | GLB faces | peak MPS driver GB | driver GB after job |
|---|---|---|---|---|---|
| glasses_8809_512_s12_lv1 (first job after load) | 512/12 lv1 bf16 | 41.7 | 193,572 | 4.11 | 0.01 |
| glasses_8809_512_s12_lv1_r1 / r2 / r3 | 512/12 lv1 bf16 | 27.5 / 35.2 / 35.8 | ~193.6K | 4.12 | 0.01 / 0.01 / 0.01 |
| glasses_8811_512_s12_lv1 | 512/12 lv1 bf16 | 47.5 | 199,791 | 4.11 | 0.01 |
| glasses_8809_512_s8_lv1 / 8811 | 512/8 lv1 bf16 | 23.1 / 33.4 | ~194–198K | 4.1 | 0.01 |
| glasses_8809_1024_s12_lv1 / 8811 | 1024/12 lv1 bf16 | 72.6 / 72.8 | ~192–196K | 5.2–6.2 | 0.01 |
| glasses_8809_1024c_s12_lv1 | 1024_cascade/12 lv1 | 70.8 | 192,010 | 5.16 | 0.01 |
| glasses_8809_512 lv0 r1 / r2 / r3 | 512/12 **lv0** bf16 | 46.0 / 42.9 / 48.0 | ~193.7K | 16.86 | 16.80 / 16.80 / 16.80 |
| glasses_8811_512_s12_lv0 | 512/12 lv0 | 59.6 | 199,795 | 16.86 | 16.80 |
| glasses_8809 / 8811 1024 lv0 | 1024/12 lv0 | 63.3 / 59.9 | ~192–196K | 17.9 / 19.0 | 16.80 |
| glasses_8809 / 8811 512 fp16 | 512/12 lv1 **fp16 DiT** (PR #12) | 30.8 / 32.4 | 192,891 / 179,771 | 4.11 | 0.01 |
| glasses_8809_1024_s12_fp16 | 1024/12 lv1 fp16 DiT | 48.8 | 192,384 | 4.28 | 0.01 |
| glasses_8809_512_s12_convnone | 512/12 lv1 `SPARSE_CONV_BACKEND=none` | 39.5 | 193,691 | 4.11 | 0.01 |
| glasses_8809_rmbg_512_s12_lv1 | RGB crop through **RMBG-2.0** | 43.7 | 196,073 | 6.19 | 0.01 |
| glasses_8809_512_s12_lv1_alphaauto | `alpha_mode=auto` | 29.6 | 193,664 | 4.11 | 0.01 |
| example_backpack_512_s12_lv1 | TRELLIS example (easy object) | 99.1 | 200,555 (raw 4.16M) | 6.28 | 0.01 |

What the comparisons show:
- **Steps 8 vs 12:** about 25% faster, but clearly worse geometry: lenses and frame are peppered with pinholes
  (8809: 14.1K components and 10.7K boundary edges, against 1.9K and 4.7K at 12 steps). **Use 12.**
- **512 vs 1024:** 1024 costs about 20 s more. Geometry is cleaner (8811 at 1024: one main component with 98% of faces,
  only 101 boundary edges). Texture is similar after the 200K-face simplify. `1024_cascade` is about the same as 1024.
- **low_vram False:** no speed gain (the sparse-structure stage dominates and is compute-bound, not transfer-bound),
  and it pins 16.8 GB. **Keep True.**
- **fp16 DiT (PR #12):** maybe 0–30% faster (too noisy to tell). On 8811 the lenses came out perforated (see below).
  Available as `--dit-dtype float16` but not the default.
- **conv backend `none` vs `flex_gemm`:** about the same diffusion time, but the decoders are slower (decode 8.0 + 4.6 s against 2.8 + 0.4 s). Keep flex_gemm.
- **Time is spent in** sparse-structure sampling (about 9 s, fixed) and the bake (8–15 s). Everything else is a few seconds at 512.

## Glasses quality (inputs: SAM 2.1 RGBA cut-outs `spike/out/cutout_8809.png` and `cutout_8811.png`)

Previews: `ml/trellis/outputs/<job>_preview.png`. Mesh stats come from `preview.py`, with vertices welded by position.

- **Frame front:** survives well in every run. It's a single solid piece, the green colour is right, and the Ray-Ban
  logo on the temple is legible in the texture.
- **Thin temples:** survive. The 8811 view (both temples visible) gives complete temples with the bent ear tips.
  On 8809 the far temple is partly hidden in the photo, and its inner side comes out ragged with a few floating
  fragments. 1024 is cleaner than 512.
- **Clear lenses:** TRELLIS makes them **solid, opaque surfaces textured with whatever showed through them**:
  desk wood grain, and at 1024 even the Rubik's-cube reflection from the 8809 photo appears as a coloured patch on the left lens.
  Baked alpha comes out at about 1.0 everywhere, so `alpha_mode=auto` still picks OPAQUE. Lens surfaces are thin.
  At 512 they get pinholes (white specks), and in the fp16 8811 run the lenses were mostly perforated.
  The lens is a separate sheet inside the frame rim, so a splitter can find it, but its texture is wrong
  (it shows the background). Milestone 1 could re-material lens parts as transparent glass after splitting.
- **Hinge screws / rivets:** visible as **small dots in the texture** at both hinges (the two front rivets), with
  barely any geometry. They won't come out as separate parts.
- **Nose pads:** present as small bumps behind the bridge in the 8811 runs.
- Main component holds 94–98% of faces. The rest is small floaters (hundreds of tiny components, up to a few hundred faces each).
  The splitter should drop or merge them.

**RMBG path vs SAM cut-out:** RMBG-2.0 on a manual RGB crop of IMG_8809 isolated the glasses cleanly
(the lenses kept the desk showing through, the same as the SAM cut-out) and gave a comparable mesh. The SAM RGBA path skips RMBG and is the production path.

**Recommended defaults for M1:** `pipeline_type=512` (or `1024` when quality matters, about +20 s), `steps=12`,
`texture_size=1024`, low_vram=True, bf16. GLBs for the parts threads:
`ml/trellis/outputs/glasses_8809_512_s12_lv1_clean.glb`, `glasses_8811_512_s12_lv1_clean.glb`,
`glasses_8809_1024_s12_lv1_clean.glb`, `glasses_8811_1024_s12_lv1_clean.glb` (the best one).
They are Y-up glTF inside the [-0.5, 0.5]³ box (longest side about 1), with one mesh and a PBR material (baseColor + metallicRoughness, 1024²).
