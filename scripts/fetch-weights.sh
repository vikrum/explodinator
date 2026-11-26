#!/usr/bin/env bash
# Download every model weight explodinator needs, up front, so the first run after a cache wipe
# doesn't stall for ~17 GB of downloads inside the mesh step.
#
#   ./scripts/fetch-weights.sh                  # trellis + parts + p3sam (the default pipeline)
#   ./scripts/fetch-weights.sh partfield        # just the named groups
#   ./scripts/fetch-weights.sh all              # everything, including PartField
#
# Groups:
#   trellis    microsoft/TRELLIS.2-4B (~17 GB), TRELLIS-image-large ss decoder, DINOv3 ViT-L (gated),
#              RMBG-2.0 (gated)                                  -> Hugging Face cache
#   parts      facebook/sam2.1-hiera-large (~0.9 GB)             -> Hugging Face cache
#   p3sam      tencent/Hunyuan3D-Part p3sam.safetensors (~0.45 GB) -> ml/p3sam/weights/
#   partfield  mikaelaangel/partfield-ckpt (~1.2 GB), only for EXPLODINATOR_SEGMENT_METHOD=partfield
#
# Only the files the servers actually load are fetched (e.g. no RMBG ONNX exports, no duplicate
# SAM .pt). Already-cached files are skipped, so re-running is cheap. Respects HF_HOME / HF_HUB_CACHE.
# Needs `hf auth login` with access granted to the gated DINOv3 and RMBG-2.0 repos.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# --- find an hf CLI: any of our venvs has huggingface_hub, else uvx ----------
HF=()
for v in parts p3sam trellis; do
  if [[ -x "$ROOT/ml/$v/.venv/bin/hf" ]]; then HF=("$ROOT/ml/$v/.venv/bin/hf"); break; fi
done
if [[ ${#HF[@]} -eq 0 ]]; then
  if command -v uvx >/dev/null 2>&1; then
    HF=(uvx --from huggingface_hub hf)
  else
    echo "ERROR: no hf CLI found. Run 'cd ml/parts && uv sync' (or install uv) first." >&2
    exit 1
  fi
fi

# --- which groups ---------------------------------------------------------------
SEL=("$@")
[[ ${#SEL[@]} -eq 0 ]] && SEL=(trellis parts p3sam)
[[ " ${SEL[*]} " == *" all "* ]] && SEL=(trellis parts p3sam partfield)
for g in "${SEL[@]}"; do
  case "$g" in trellis|parts|p3sam|partfield) ;; *) echo "ERROR: unknown group '$g' (trellis|parts|p3sam|partfield|all)" >&2; exit 2 ;; esac
done

# --- auth -------------------------------------------------------------------------
if ! who="$("${HF[@]}" auth whoami 2>/dev/null)"; then
  echo "ERROR: not logged in to Hugging Face. Run: uvx --from huggingface_hub hf auth login" >&2
  exit 1
fi
echo "[weights] Hugging Face user: $(printf '%s' "$who" | head -1)"

FAILED=()

# fetch <label> <repo> [hf download args...]
fetch() {
  local label="$1" repo="$2"; shift 2
  echo
  echo "[weights] $label ($repo)"
  local log
  log="$(mktemp -t explodinator-weights)"
  if "${HF[@]}" download "$repo" "$@" 2>&1 | tee "$log"; then
    rm -f "$log"
    return 0
  fi
  if grep -qiE "gated|403|401|access denied|requires approval|awaiting|not in the authorized list" "$log"; then
    echo "[weights] ERROR: no access to $repo. Request it at https://huggingface.co/$repo (as the user shown above), then re-run." >&2
  else
    echo "[weights] ERROR: download of $repo failed (see output above)." >&2
  fi
  rm -f "$log"
  FAILED+=("$repo")
}

for g in "${SEL[@]}"; do
  case "$g" in
    trellis)
      # Pipeline loads every ckpt it lists (512 + 1024 + cascade variants) via hf_hub_download.
      fetch "TRELLIS.2-4B" microsoft/TRELLIS.2-4B --exclude ".gitattributes" --exclude "README.md"
      # Sparse-structure decoder is pulled from the original TRELLIS repo.
      fetch "TRELLIS sparse-structure decoder" microsoft/TRELLIS-image-large \
        ckpts/ss_dec_conv3d_16l8_fp16.json ckpts/ss_dec_conv3d_16l8_fp16.safetensors
      fetch "DINOv3 ViT-L/16 (gated)" facebook/dinov3-vitl16-pretrain-lvd1689m \
        config.json preprocessor_config.json model.safetensors
      # Loaded at pipeline start even though explodinator always passes an RGBA cut-out.
      fetch "RMBG-2.0 (gated)" briaai/RMBG-2.0 \
        config.json preprocessor_config.json BiRefNet_config.py birefnet.py model.safetensors
      ;;
    parts)
      fetch "SAM 2.1 large" facebook/sam2.1-hiera-large \
        config.json preprocessor_config.json processor_config.json model.safetensors
      ;;
    p3sam)
      # segment.py looks for ml/p3sam/weights/p3sam/p3sam.safetensors before falling back to the HF cache.
      fetch "P3-SAM" tencent/Hunyuan3D-Part p3sam/p3sam.safetensors --local-dir "$ROOT/ml/p3sam/weights"
      ;;
    partfield)
      fetch "PartField" mikaelaangel/partfield-ckpt model_objaverse.ckpt
      ;;
  esac
done

echo
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[weights] FAILED: ${FAILED[*]}" >&2
  exit 1
fi
echo "[weights] done: ${SEL[*]}"
