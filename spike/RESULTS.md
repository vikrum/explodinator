# Milestone 0 spike — results

Nov 25, 2026 · Apple M5 Max (40-core GPU, 128 GB) · macOS 26.6

**Milestone 0 is done, and the Milestone 1 "done when" check passes on Vikrum's glasses.** An upload of `IMG_8811`
became five named parts in about 84 s, through the real app with no manual clicks:

| Part | Name from Claude |
| --- | --- |
| frame front | frame front |
| right temple | right temple arm |
| left temple | left temple arm |
| left lens | left lens |
| right lens | right lens |

The parts explode cleanly and the view saved to the library. `IMG_8809` gave the same five parts plus a hinge and a small
fragment.

Detail per thread: [trellis_bench.md](trellis_bench.md), [p3sam_notes.md](p3sam_notes.md),
[parts_notes.md](parts_notes.md).

## Answers to the PRD open questions

### Which part-splitting route works on the Mac?

**Hunyuan3D-Part P3-SAM, ported to MPS** (`ml/p3sam/`). It's now the default.

- The CUDA-only sparse-conv library (spconv) is replaced with a pure-PyTorch submanifold conv. It matches a reference implementation within 1e-4.
- Run with `--mask-select finest --finest-min-iou 0.4`. Without it, P3-SAM merges thin temples into the frame on some meshes.

| Route | Glasses split correctly (frame / 2 lenses / 2 temples) | Time |
| --- | --- | --- |
| **P3-SAM (finest)** | every mesh tried | 10–24 s |
| SAMesh (SAM 2.1 on 16 renders, lifted to faces) | 1 of 3; tends to split the object into left and right halves | 13–19 s |
| PartField k=8 | 0 of 3; temples OK, lens/rim boundaries noisy | 9–11 s |

PartCrafter and X-Part were not tried. Both generate new, untextured geometry, which breaks the "exact object"
requirement.

### How long does the pipeline take, and does it fit in 5 minutes?

**Yes, with plenty of room: about 1¼ minutes from upload to a named view.** Measured through the app, warm, with nothing
else on the GPU:

| Step | Time |
| --- | --- |
| Isolate (Apple Vision auto-mask) | 0.4 s |
| Identify (Claude `claude-opus-5-5`, effort low) | about 3.5 s |
| Mesh (TRELLIS.2-4B, 1024 / 12 steps, textured, Metal bake) | 44–55 s |
| Split (P3-SAM) | 13–20 s |
| Parts (split, merge slivers, cap cuts, GLB) | about 2 s |
| Name parts (one Claude call, 5–7 images) | about 2.5 s |
| **Upload → named exploded view** | **70–84 s** |

Starting the servers takes about 65 s more, once (TRELLIS load), and is not counted above. The PRD's M4 Pro figure was 3 min 20 s
for the mesh alone.

**Memory:** TRELLIS peaks at 5.2 GB of MPS memory (19 GB process RSS), P3-SAM at about 12 GB, and SAM 2.1 at about 2 GB.
Everything stays loaded, far below the default GPU wired limit of about 96 GB. No growth across 30 or more runs. There's no need
to raise `iogpu.wired_limit_mb`.

### Can the mesh step use extra photos?

**No.** Neither TRELLIS.2 nor trellis-mac has a multi-image mode. The only one is unmerged upstream PR #104, and testers
report distorted shapes. **Optional extra angles drop out of Milestone 1.** The upload still accepts and stores them, but
they aren't used.

### Do thin frames, clear lenses and tiny screws survive?

- **Frames and temples:** yes, solid and textured. Temple edges are a little ragged at 1024, and more so at 512. 1024 is
  the default (`EXPLODINATOR_TRELLIS_PIPELINE`).
- **Clear lenses:** only if the cut-out includes them.
  - Apple Vision's mask treats clear lenses as background, so TRELLIS built an empty frame.
  - **Fix shipped:** `/cutout` now fills enclosed, compact, convex holes (`fill_lens_holes`, solidity ≥ 0.85). Long thin gaps,
    such as a temple crossing behind the frame, stay open.
  - The lenses then come out as opaque sheets painted with the desk behind them. P3-SAM still separates them cleanly.
  - The naming prompt now tells Claude about this, so they're named "left lens" and "right lens" rather than "backdrop patch".
- **Screws and hinge rivets:** they appear only as texture dots and never become separate parts. Hinges sometimes come out as
  a small fragment part.

### How many parts should a view aim for, and how small a part is worth separating?

- **Aim for about 4–8 parts. Merge anything under 0.5% of surface area into its neighbour** (the `/parts` `min_area_frac` default).
- The glasses naturally give 5–7 parts.
- P3-SAM has no target part count. `EXPLODINATOR_SEGMENT_K` caps the count by merging the smallest neighbouring parts.

### How will milestone 2 invent internal parts?

This was deferred, as the PRD planned. The candidate is HoloPart (complete hidden geometry for each part) or a part generator for the
interior, but neither has been looked at on the Mac.

## Risks and what's left

1. **Lenses look like desk-coloured discs.** Next step: have the naming call also flag see-through parts and render them as tinted
   glass in the viewer. That needs a small change to the database schema.
2. **Cut caps:** a few stray grey wedges appear on very ragged cut boundaries (`parts_notes.md`).
3. **The Swift fallback cut-out** (used only when the parts server is down) doesn't fill lens holes yet.
4. **Licences** (fine for personal use, but they block a public launch):
   - Tencent Hunyuan3D-Part excludes the EU, UK and South Korea.
   - RMBG-2.0 is CC BY-NC.
   - DINOv3 is under Meta's licence.
   - PartField is NVIDIA non-commercial. It's vendored but not the default.
5. **Privacy:** the cut-out and the part renders are sent to the Claude API. Nothing else leaves the Mac.
6. **The GPU watchdog** can produce an empty mesh (trellis-mac #8). It never happened in about 30 runs, and there's a retry-once guard.

## How to run

```sh
./scripts/dev.sh                 # web :3000 + TRELLIS :8101 + parts :8102 (PORT=3100 if 3000 is taken)
```
Setup per component: `ml/trellis/setup.sh`, `cd ml/parts && uv sync`, `cd ml/p3sam && uv sync`,
`cd web && npm install`. The API key goes in the repo-root `.env` as `EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY`.
