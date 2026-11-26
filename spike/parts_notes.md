# Parts server, segmenters and postprocess: spike notes (threads C and D)

Run on 2026-11-25 on an M5 Max (128 GB, macOS 26.6) with torch 2.15.0 on MPS. The GPU was shared with the TRELLIS and P3-SAM agents, so timings are noisy.

## Starting the server

```
cd ml/parts && uv run uvicorn server:app --host 127.0.0.1 --port 8102
```

- SAM 2.1-large preloads in a background thread at startup and takes about 13 s. `/health` reports `sam_loaded`.
- Environment variables: `PARTS_DEVICE=mps|cpu`, `SAM2_MODEL=facebook/sam2.1-hiera-base-plus`, `PARTS_PRELOAD_SAM=0`.
- The stub for the web app is made with `cd ml/parts && uv run python make_stub.py`, which writes `ml/parts/outputs/stub/stub_parts.glb` and `stub_parts.json`.
- The bench runs against a live server: `uv run python bench_parts.py [--methods ...] [GLB ...]`. It writes `outputs/bench/results.jsonl` and `spike/out/bench/*.png`.
- To make previews: `ml/parts/.venv/bin/python spike/render_labels.py MESH.glb LABELS.npy --out x.png`. To preview a parts GLB, use `spike/render_labels.py parts.glb --explode 0.3 --out x.png`.

## API contract

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{ok, device, methods_available, mps_driver_gb, sam_loaded, partfield_loaded, errors}` |
| `POST /sam/embed` | `{image_path}` | `{image_id, width, height}`. The last 16 embeddings are cached in memory. |
| `POST /sam/click` | `{image_id, points:[[x,y,1\|0]], out_path}` | `{mask_path, score}`. The mask is an L-mode PNG, 255 = object, at full display resolution. |
| `POST /cutout` | `{image_path, mask_path, out_path, fill_holes?=false, crop?=true, feather_px?=1.5}` | `{out_path, bbox:[x0,y0,x1,y1]}`. The output is RGBA. By default it is cropped to a square around the mask with 8% padding. |
| `POST /segment` | `{glb_path, method: samesh\|partfield\|p3sam, k?, out_dir}` | `{labels_path, n_parts, timings, face_count, ...}`. For partfield the response also has `labels_by_k` (k = 2..20). |
| `POST /parts` | `{glb_path, labels_path, out_dir, min_area_frac?=0.005, cap?=true}` | `{glb_path, parts_json_path, n_parts, timings}` |

**Image coordinates.** Every photo is passed through `PIL.ImageOps.exif_transpose` first, so clicks, masks and bboxes are in display orientation. For the iPhone JPEGs that means 3024x4032 portrait, with the origin at top-left.

**Face order.** `labels.npy` is int32 with one label per face of `trimesh.load(glb_path, force='mesh')`. For a multi-primitive GLB, that face order is `trimesh.util.concatenate(trimesh.load_scene(glb).dump())`: every primitive instance in `scene.graph.nodes_geometry` order, with transforms baked in and faces stacked without reordering. Note that this order is trimesh's graph order, not the glTF node order; for the stub it comes out reversed. P3-SAM (`ml/p3sam`) uses the same convention. A label below 0 means unassigned.

**Output GLB.**
- Each part is an empty node `part_NN` (00 is the largest) with an identity transform, in the original world coordinates, +Y up.
- Its children are `part_NN_surface` (plus `_1`, `_2` and so on if several source primitives contribute), which keeps the original UVs and material, and an optional `part_NN_cap` with the material `cut` (grey, doubleSided).
- To identify the part from a three.js raycast, walk up to the ancestor whose name matches `/^part_\d+$/`.
- `parts.json` holds `{parts:[{id, face_count, area, area_frac, centroid, bbox_min, bbox_max, has_cap}], object_centroid, object_radius, bbox_min, bbox_max, n_parts, cap_stats}`. Centroids are area-weighted.
- `labels_final.npy` holds the cleaned labels.

## Methods

- **PartField** (vendored in `ml/parts/partfield/`, NVIDIA non-commercial licence, commit 373025d):
  - `torch_scatter` is replaced with `scatter_reduce`, the cuda devices and autocast are fixed, and boto3/loguru/distutils are made optional.
  - Lightning is bypassed with a plain `nn.Module`. Weights come from `mikaelaangel/partfield-ckpt`, using the cfg stored in the checkpoint.
  - Features come from a 100k-point cloud; for each face, the mean triplane feature is taken over 4–64 random points.
  - Clustering is Ward agglomerative with face-adjacency connectivity, with MST bridges between components (as in upstream `--option 1`). For meshes over 40k faces, an early-stopped Ward pass first groups faces into 40k leaves.
  - The default k is 8; all k from 2 to 20 are saved.
- **SAMesh:**
  - Renders 16 views at 640 px with a torch software rasterizer (`raster.py`, headless, with face-ID, depth and barycentric buffers and textured shading).
  - Runs SAM 2.1 automatic masks: a 24x24 grid of prompts limited to the foreground, filtered on score above 0.7 and stability above 0.85, then NMS.
  - Paints the masks from large to small to get a partition of each view, and assigns each face to the dominant mask in that view.
  - Builds a graph of cross-view region overlaps (threshold 0.5) and finds Louvain communities. Faces are then labelled by pixel vote, smoothed, and unseen faces filled from neighbours.
- **P3-SAM:** a subprocess call, `ml/p3sam/.venv/bin/python -m p3sam_mac.segment --mesh … --out … --no-preview`, with cwd `ml/p3sam` and a 900 s timeout. It returns 503 if that environment is missing.

## Postprocess (`postprocess.py`)

Labels are cleaned in five steps:
1. Fill unassigned faces.
2. Run two passes of majority smoothing over face adjacency. Adjacency is built on position-welded vertices, so UV seams don't break it.
3. Split each label into connected pieces.
4. Merge pieces under `min_area_frac` into the neighbour that shares the longest edge length (or the nearest part if the piece is disconnected). Larger pieces rejoin their original label.
5. Relabel by area.

Caps are built only on "cut" loops, meaning more than half of the loop's edges are shared with another label. The original TRELLIS holes (dozens per part) are left alone.
- Two parallel, nearby loops get a stitched band between them.
- A lone loop gets a disc from PCA-plane projection and earcut. If that fails, pymeshlab `meshing_close_holes` is tried on the faces around the loop, and the last resort is a centroid fan.
- A cap is dropped if its interior lies on existing surface (median distance under 6% of the loop diameter). That is the frame/lens sheet case.
- A cap is also dropped if its generalized winding number with respect to the source mesh is below 0.6 (it spans empty space).

## Results (TRELLIS glasses at about 193k faces, plus Khronos assets)

| Mesh | Method | segment s | raw parts | final parts | /parts s | Quality |
|---|---|---|---|---|---|---|
| glasses_8809_512 | samesh | 12.8 | 5 | 5 | 5.4 | **frame, lens L, lens R, 2 temples** (target met; one lens takes a little rim) |
| glasses_8809_512 | partfield k8 | 10.2 | 8 | 8 | 4.1 | temples are clean; lens/rim is split noisily; at k=5 it gets temples and 2 lenses, but the frame is split left/right |
| glasses_8809_512 | p3sam | 21.7 | 3 | 3 | 5.6 | 2 lenses are clean, but frame and temples come out as one part |
| glasses_8809_1024 | samesh | 13.7 | 5 | 5 | 3.3 | temples are separate, but each lens comes with its half of the frame (left/right halves) |
| glasses_8809_1024 | partfield k8 | 8.6 | 8 | 8 | 2.2 | lenses, temples and rim fragments |
| glasses_8809_1024 | p3sam | 20.1 | 10 | 9 | 3.4 | **frame, 2 lenses, 2 temples** plus small extras: best on this mesh |
| glasses_8811_1024 | samesh | 18.9 | 5 | 5 | 2.4 | one lens is separate; the other lens merges with the frame |
| glasses_8811_1024 | partfield k8 | 10.6 | 8 | 8 | 1.5 | lenses come out with rims; temples are separate |
| glasses_8811_1024 | p3sam | 18.5 | 7 | 7 | 2.9 | **frame, 2 lenses, 2 temples** (one bad cap wedge in a lens opening) |
| Chair (10k faces) | samesh / partfield / p3sam | 21.6 / 1.0 / 22.4 | 7 / 8 / 12 | 7 / 8 / 12 | ≤0.5 | all three are sensible. P3-SAM is the finest (legs and stretchers separate). PartField splits the seat cushion into top and bottom. |
| Barn lamp (10k faces) | samesh / partfield / p3sam | 10.9 / 0.7 / 19.6 | 8 / 8 / 16 | 8 / 8 / 15 | ≤1.3 | (see `spike/out/bench/compare_AnisotropyBarnLamp.png`) |

The side-by-side renders are in `spike/out/bench/compare_*.png` (exploded parts, with the samesh, partfield and p3sam columns in that order) and `*_raw.png` (raw labels).

**Load time and memory.**
- SAM 2.1-large: about 13 s to load. A 12 MP embed takes about 2 s cold and well under 1 s warm. A click takes 0.2–0.9 s, and `/cutout` takes 0.5–1.5 s.
- PartField: 0.6 s to load.
- `mps_driver_gb` on `/health` after a mixed workload is 2.8–4.7 GB with SAM and PartField resident. A standalone SAMesh run peaked at about 10.5 GB of driver memory, mostly cache that `empty_cache` releases.
- P3-SAM runs in its own process, so its memory isn't counted here. It takes about 20 s per glasses mesh, including the model load in the subprocess.

**Takeaways.**
- None of the three methods wins every glasses mesh. P3-SAM gave the target part set on 2 of 3 and SAMesh on 1 of 3; PartField at a fixed k never did (it needs k chosen per object, and its lens/frame boundaries are noisy).
- Each method takes under 25 s, so running all three and letting the user, or a cheap heuristic, pick is affordable within the 5-minute budget. A good heuristic: prefer the result with 4–8 parts in which no part exceeds 50% of the area.
- Clear lenses survive TRELLIS as solid sheets, because SAM includes the lens in the mask and the table texture shows through. That makes "lens" a real separable part.
- Caps: the frame/lens cut runs along a sheet, so its loops are mostly (correctly) left open rather than filled with grey discs. Temple and hinge cuts get discs.
- Postprocess takes 1.5–5.6 s on about 190k faces. The time goes into the winding-number test on MPS, the pymeshlab fallback, and Python loops over edges.

## Known issues

- The SAMesh result depends on TRELLIS geometry and texture (frame vs lens contrast). Untuned knobs: Louvain `resolution`, `overlap_thresh`, `n_views`.
- On the very irregular TRELLIS cut boundaries, loops fragment at pinch vertices. The fragments are capped individually, and some are dropped as "outside". A few odd cap wedges remain (for example p3sam on 8811).
- PartField's `k` default of 8 is arbitrary. `labels_by_k` lets the UI offer more or fewer parts without re-running the model.
- `torch` must be imported before `pymeshlab`. Otherwise a libomp clash segfaults the first MPS op; `postprocess.py` and `server.py` import torch first.
