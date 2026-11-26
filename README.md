# explodinator

Upload a photo of an object and get an interactive 3D exploded view of it. Everything runs on your Mac, apart
from two small Claude API calls that name the object and its parts.

<img width="1847" height="1162" alt="Screenshot 2026-11-26 at 10 30 54" src="https://github.com/user-attachments/assets/b55ccab6-fb43-4282-82ba-8f4caa7f7fcb" />


1. **Upload** a photo, for example a pair of glasses on a desk.
2. **Isolate:** the app cuts the object out automatically. Click to correct the cut-out if needed.
3. **Identify:** Claude suggests what the object is. Photos of people and animals are politely refused.
4. **Generate:**
   - TRELLIS.2 builds a textured 3D mesh from the cut-out.
   - Hunyuan3D-Part P3-SAM splits the mesh into parts.
   - The cut faces are capped.
   - Claude names each part.
5. **Explore:** drag a slider to explode the parts outward, orbit the model, and click a part to see its name.
6. **Save** the view to a local library, then rename it or reopen it later.

On an M5 Max a run takes about 70–90 s from upload to a named exploded view. See [spike/RESULTS.md](spike/RESULTS.md) for timings,
memory and quality findings, and [Exploded View App — PRD.md](<Exploded View App — PRD.md>) for the product spec.

## System requirements

The app is only tested on an **Apple M5 Max (40-core GPU, 128 GB unified memory), macOS 26.6**. Other Apple Silicon Macs
should work, but haven't been tried.

| | Requirement |
| --- | --- |
| Hardware | Apple Silicon Mac. Intel and non-Mac machines are not supported: the ML runs on Metal/MPS and the cut-out uses Apple Vision. |
| Memory | **64 GB or more recommended.** With all three servers warm, the processes hold about 35 GB: TRELLIS about 19 GB RSS, P3-SAM about 12 GB at its peak, SAM 2.1 about 2 GB. 32 GB machines will probably swap or fail. |
| Disk | About **30 GB free**: roughly 17 GB of TRELLIS weights, about 2 GB of other weights, plus the virtualenvs and Metal builds. |
| macOS | 14 or later (the Vision foreground-instance API). Tested on 26.6. |
| Xcode | Full **Xcode.app**, not just the Command Line Tools. It compiles the Metal shaders and the Swift CLI. `ml/trellis/setup.sh` downloads the Metal toolchain component if it's missing. |
| Node | 24.x (tested with 24.21). The app uses the built-in `node:sqlite`. npm 11 or later; tested with npm 12.2.3. |
| Python | [uv](https://docs.astral.sh/uv/) with Python **3.11** (TRELLIS) and **3.12** (parts, P3-SAM): `uv python install 3.11 3.12`. |
| Accounts | A **Hugging Face** account with access granted to the gated [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (manual approval, so request it early) and [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0). An **Anthropic API key**. |

## Architecture

```
                      Browser (React 19 + three.js / react-three-fiber)
                        │  upload, click to correct, explode slider,
                        │  offscreen part renders for naming
                        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ web/  Next.js 16 (App Router, Turbopack)                    :3000    │
│   API routes · SSE job progress · single GPU job queue               │
│   node:sqlite (data/explodinator.db) · files under data/             │
│   Claude API (claude-opus-5-5): identify object, name parts ─────────┼──► api.anthropic.com
└──────┬───────────────────────────┬────────────────────────┬──────────┘
       │ exec                      │ HTTP                   │ HTTP
       ▼                           ▼                        ▼
 ml/isolate-swift/          ml/trellis/  :8101        ml/parts/  :8102
 `fgmask` Swift CLI         FastAPI, Python 3.11      FastAPI, Python 3.12
 Apple Vision foreground    TRELLIS.2-4B on MPS       SAM 2.1 click cut-out, lens-hole fill
 masks (auto cut-out)       via trellis-mac           mesh splitting:
                            image → textured GLB        P3-SAM (default, subprocess) ──► ml/p3sam/
                                                        PartField / SAMesh (alternatives)
                                                      postprocess: merge slivers, cap cuts,
                                                        export GLB with part_NN nodes + parts.json
```

### Pipeline

| Stage | Where | What happens | Typical time |
| --- | --- | --- | --- |
| Isolate | `fgmask` (Vision), then `:8102 /cutout` | Automatic foreground mask; enclosed, lens-like holes are filled; SAM 2.1 point prompts correct it | under 1 s |
| Identify | Next → Claude | Structured output `{subject, candidates[5]}` | about 3.5 s |
| Mesh | `:8101 /mesh` | TRELLIS.2-4B, 1024 pipeline, 12 steps, Metal texture bake | 45–55 s |
| Split | `:8102 /segment` → `ml/p3sam` | P3-SAM finest masks → one label per face | 13–20 s |
| Parts | `:8102 /parts` | Split by label, merge parts under 0.5% of surface area, cap cuts, write GLB and `parts.json` | about 2 s |
| Name | Browser → Next → Claude | Renders each part highlighted and on its own, then one structured-output call | about 2.5 s |

Each part's explode offset is `normalize(partCentroid − objectCentroid) × t × 1.2 × radius`, with `t` from 0 to 1 on the slider.

### Design notes

- **Separate Python environments.** trellis-mac compiles Metal extensions against its own torch build. The parts and P3-SAM
  environments use a different Python and dependency set, so all three stay separate. The parts server runs P3-SAM as a subprocess
  using `ml/p3sam/.venv`.
- **One GPU job at a time.** `web/lib/jobs/runner.ts` keeps an in-process queue so MPS work never overlaps. Progress is saved to
  SQLite and streamed to the browser over SSE.
- **Warm models.** Each ML server loads its models once and keeps them in memory. MPS memory is freed after every
  request, and `/health` reports memory use.
- **Face-label convention.** Labels index the faces of `trimesh.load(glb, force='mesh')` (see `ml/parts/postprocess.py`).

## Repository layout

```
web/                 Next.js app: app/ (pages + API routes), components/ (viewer, wizard), lib/ (db, jobs, Claude, ML clients)
ml/trellis/          TRELLIS.2 server, setup.sh, patches for trellis-mac, bench tools        → ml/trellis/README.md
ml/parts/            Parts server: SAM 2.1, PartField, SAMesh, postprocess, stub generator
ml/p3sam/            Hunyuan3D-Part P3-SAM ported to MPS (pure-PyTorch spconv shim) + tests  → ml/p3sam/NOTICE
ml/isolate-swift/    `fgmask` Swift CLI (Apple Vision foreground masks, normalize, cutout)
scripts/             dev.sh (starts the whole stack), fetch-weights.sh (downloads model weights)
spike/               Milestone 0 write-ups: RESULTS.md, trellis_bench.md, p3sam_notes.md, parts_notes.md
data/                Runtime data, gitignored: explodinator.db, jobs/, library/, logs/
```

## Setup

Run these steps once, from the repo root. TRELLIS is the slow one: it clones and compiles the Metal dependencies.

```sh
# 0. Prerequisites
brew install uv                       # or see docs.astral.sh/uv
uv python install 3.11 3.12
xcode-select -p                       # Xcode.app must be installed (setup.sh finds it even if this points at CLT)

# 1. Hugging Face login (needs access to the gated DINOv3 and RMBG-2.0 repos)
uvx --from huggingface_hub hf auth login

# 2. Anthropic key
cp .env.example .env                  # then set EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY in .env

# 3. TRELLIS.2 worker (clones trellis-mac at a pinned commit, applies patches, builds Metal deps)
(cd ml/trellis && ./setup.sh)

# 4. Parts server and P3-SAM
(cd ml/parts && uv sync)
(cd ml/p3sam && uv sync)

# 5. Swift cut-out CLI (dev.sh also builds it if missing)
(cd ml/isolate-swift && swift build -c release)

# 6. Web app
npm --prefix web install

# 7. Model weights (about 20 GB; optional, see below)
./scripts/fetch-weights.sh
```

### Model weights

The servers download any missing weights the first time they need them. Without step 7, the first run stalls for a long time
while about 18 GB downloads inside the mesh step. `scripts/fetch-weights.sh` downloads everything up front instead, and stops
early with a clear message if you're not logged in to Hugging Face or haven't been given access to a gated model. Files already
downloaded are skipped, so it's quick to re-run and safe to run after clearing the cache to free disk space.

```sh
./scripts/fetch-weights.sh              # trellis + parts + p3sam (what the default pipeline uses)
./scripts/fetch-weights.sh trellis      # one or more groups: trellis | parts | p3sam | partfield
./scripts/fetch-weights.sh all          # everything, including PartField
```

| Group | Models | Stored in | Size |
| --- | --- | --- | --- |
| `trellis` | `microsoft/TRELLIS.2-4B`, the sparse-structure decoder from `microsoft/TRELLIS-image-large`, `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated), `briaai/RMBG-2.0` (gated) | Hugging Face cache | about 18 GB |
| `parts` | `facebook/sam2.1-hiera-large` | Hugging Face cache | about 0.9 GB |
| `p3sam` | `tencent/Hunyuan3D-Part` → `p3sam/p3sam.safetensors` | `ml/p3sam/weights/` | about 0.45 GB |
| `partfield` | `mikaelaangel/partfield-ckpt` (only for `EXPLODINATOR_SEGMENT_METHOD=partfield`) | Hugging Face cache | about 1.2 GB |

The script fetches only the files the servers load, so it skips RMBG's ONNX exports and SAM's duplicate `.pt` checkpoint.
The Hugging Face cache is `~/.cache/huggingface/hub` unless `HF_HOME` or `HF_HUB_CACHE` is set.

**Freeing disk space:** recent `huggingface_hub` versions keep the files in one shared `hub/blobs/` folder, so deleting a single model's
folder frees almost nothing. Use `uvx --from huggingface_hub hf cache scan` and `hf cache rm`, or delete the whole `hub/`
folder, and keep `~/.cache/huggingface/token` so you stay logged in. Then re-run `./scripts/fetch-weights.sh`.

Every TRELLIS server start takes about 65 s to load the pipeline, even with the weights already downloaded.

## Running

```sh
./scripts/dev.sh                 # TRELLIS :8101, parts :8102, web :3000
PORT=3100 ./scripts/dev.sh       # if :3000 is taken
SKIP_ML=1 ./scripts/dev.sh       # web only (UI work against the stub model)
```

Then open http://127.0.0.1:3000, or whichever port you chose.

`dev.sh` loads the repo-root `.env` and builds `fgmask` if it's missing. It starts each ML server whose virtualenv exists,
then runs `next dev` and prints when each service comes up or goes down.
- **Logs:** go to `data/logs/{trellis,parts}.log`. The web server logs to the terminal.
- **Stopping:** Ctrl-C stops everything the script started.
- **Already-running servers:** if a server already answers on its port, `dev.sh` reuses it and doesn't stop it on exit.
  Stop those yourself, for example with `pkill -f ml/parts/server.py`.

You can also start the servers one at a time:

```sh
ml/trellis/.venv/bin/python ml/trellis/server.py     # wait until /health reports "loaded": true
ml/parts/.venv/bin/python ml/parts/server.py
npm --prefix web run dev
```

Health checks: `curl :8101/health`, `curl :8102/health`, `curl :3000/api/health`. The app's home page also shows the status of each service.

### Developing without the GPU servers

`/view/stub` opens a synthetic multi-part pair of glasses, so you can work on the viewer and UI without TRELLIS. Generate it once with:

```sh
(cd ml/parts && uv run python make_stub.py)   # → ml/parts/outputs/stub/stub_parts.{glb,json}
```

## Configuration

All settings are environment variables in the repo-root `.env` (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY` | (required) | Claude API key for identification and part naming |
| `EXPLODINATOR_TRELLIS_PIPELINE` | `1024` | `512` (about 30 s, more ragged thin parts), `1024`, or `1024_cascade` |
| `EXPLODINATOR_SEGMENT_METHOD` | `p3sam` | `p3sam`, `partfield` or `samesh` |
| `EXPLODINATOR_SEGMENT_K` | (unset) | Optional cap on the part count; the smallest neighbouring parts are merged |
| `EXPLODINATOR_TRELLIS_URL` | `http://127.0.0.1:8101` | TRELLIS server |
| `EXPLODINATOR_PARTS_URL` | `http://127.0.0.1:8102` | Parts server |
| `EXPLODINATOR_FGMASK_BIN` | `ml/isolate-swift/.build/release/fgmask` | Swift cut-out CLI |
| `PORT` | `3000` | Web port (used by `dev.sh`) |

The ML servers also take their own options:
- **TRELLIS:** `TRELLIS_LOW_VRAM` and `TRELLIS_DIT_DTYPE`; see [ml/trellis/README.md](ml/trellis/README.md).
- **Parts server:** `PARTS_DEVICE`, `SAM2_MODEL` and `PARTS_PRELOAD_SAM=0`; see the docstring in `ml/parts/server.py`.

## Testing

```sh
(cd web && npm run lint && npx tsc --noEmit && npm run build)
(cd ml/p3sam && uv run pytest)        # spconv shim vs reference, fast heads, postprocess equivalence
```

The end-to-end check is to upload a photo, wait for the named parts, explode the view, then save and rename it. The test photos from the spike
(`spike/photos/`) aren't in the repo because they carry location EXIF data, so bring your own. Objects with a few distinct rigid
parts work best, such as glasses, a stapler or a pair of headphones.

## Troubleshooting

- **`xcrun: unable to find utility "metal"`:** install Xcode.app. `setup.sh` points `DEVELOPER_DIR` at it and downloads the
  Metal toolchain itself.
- **TRELLIS returns 401/403 while downloading weights:** your Hugging Face account hasn't been granted access to DINOv3 or RMBG-2.0 yet,
  or you're not logged in.
- **`Metal bake path is NOT active`** (from `setup.sh`), or TRELLIS refuses to load: the Metal dependencies didn't build. Re-run `ml/trellis/setup.sh` and read
  its output. The server never falls back to the CPU baker, which takes hours.
- **Empty mesh or watchdog errors:** a known trellis-mac issue (#8). The server retries once. Close other GPU-heavy apps.
- **`EADDRINUSE` on :3000:** another app holds the port. Use `PORT=3100 ./scripts/dev.sh`.
- **Parts server crashes on import:** `torch` must be imported before `pymeshlab`. The server already does this, so keep the order in new code.
- **Transparent parts look like the background.** TRELLIS paints clear lenses with whatever was behind them in the photo. The
  cut-out fills lens holes so the lenses at least exist as parts, and the naming prompt accounts for it.

## Known limitations

- Only one photo is used: TRELLIS.2 has no multi-image mode.
- Lenses and other clear parts render opaque. Tiny parts such as screws come through only as texture, never as separate parts.
- A few stray cap wedges can appear on very ragged cut edges.
- If the parts server is down, the Swift fallback cut-out doesn't fill lens holes.
- Internal parts (PRD milestone 2) aren't implemented.

## Privacy and licences

- **What leaves the Mac:** only the cut-out image and the part renders, sent to the Anthropic API. Photos, meshes and the library stay in `data/`.
- **Licences** (fine for personal use, but they rule out a public or commercial launch without review):

| Component | Licence |
| --- | --- |
| Hunyuan3D-Part (P3-SAM, vendored in `ml/p3sam`) | Tencent Hunyuan 3D-Part Community License. **Not valid in the EU, UK or South Korea**; see `ml/p3sam/NOTICE`. |
| TRELLIS.2 | MIT (Microsoft) |
| DINOv3 | Meta DINOv3 licence |
| RMBG-2.0 | CC BY-NC 4.0 (non-commercial) |
| PartField (vendored in `ml/parts/partfield`) | NVIDIA non-commercial |
| SAM 2.1 | Apache 2.0 |
